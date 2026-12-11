#include "Harness.h"

#include <MagnetaRT/Engine/ModelFiles.h>

#include <eacp/GPU/Device/Device.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <set>
#include <string>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Tap = Depthformer::Tap;

// Tools/Reference's outputs, under $MAGENTA_HOME/magenta-rt-v3/edsl.
std::string edslDataPath(const std::string& relative)
{
    return (std::filesystem::path {getMagentaHome()} / "edsl" / relative).string();
}

struct LMFiles
{
    std::string weights = edslDataPath("mrt2_small_weights_q8.safetensors");
    std::string reference = edslDataPath("reference/lm_greedy_q8.safetensors");

    bool weightsPresent() const { return std::filesystem::exists(weights); }
    bool present() const { return weightsPresent() && std::filesystem::exists(reference); }
};

// A reference tensor as floats (bf16 or f32), whole.
Vector<float> referenceFloats(const SafeTensorsFile& file, const std::string& name)
{
    const auto& info = file.tensor(name);
    auto values = Vector<float>();

    if (info.dtype == TensorDType::BF16)
    {
        auto raw = file.data<std::uint16_t>(name);
        values.resize((int) raw.size());

        for (auto i = 0; i < values.size(); ++i)
            values[i] = fromBFloat16(raw[(std::size_t) i]);
    }
    else
    {
        auto raw = file.data<float>(name);
        values.resize((int) raw.size());
        std::copy(raw.begin(), raw.end(), values.begin());
    }

    return values;
}

struct ReferenceComparison
{
    std::string name;
    double maxAbs = 0.0;
    double scale = 0.0;
    long differing = 0;
    long total = 0;
    int firstFrame = -1; // first frame with any difference

    void add(const Vector<float>& actual, const Vector<float>& expected, int first, int frame)
    {
        for (auto i = 0; i < actual.size(); ++i)
        {
            auto e = (double) expected[first + i];
            auto d = std::abs((double) actual[i] - e);
            maxAbs = std::max(maxAbs, d);
            scale = std::max(scale, std::abs(e));
            differing += d > 0.0 ? 1 : 0;

            if (d > 0.0 && firstFrame < 0)
                firstFrame = frame;
        }

        total += actual.size();
    }

    void print() const
    {
        std::printf("    %-34s max |err| %.4g (of max |ref| %.3g), differing %ld/%ld, first frame %d\n",
                    name.c_str(),
                    maxAbs,
                    scale,
                    differing,
                    total,
                    firstFrame);
    }
};

Depthformer::Conditioning conditioningOf(const SafeTensorsFile& reference)
{
    auto ids = reference.data<std::int32_t>("conditioning_ids");
    auto conditioning = Depthformer::Conditioning {};

    for (auto i = 0; i < Depthformer::conditionTokenCount; ++i)
        conditioning.tokens[(std::size_t) i] = ids[(std::size_t) i];

    conditioning.cfgMusicCoCa = 3.f;
    conditioning.cfgNotes = 1.f;
    conditioning.cfgDrums = 1.f;
    return conditioning;
}
} // namespace

// CFG binning with the shipped graph's offset: scales (3, 1, 1) are
// [27, 17, 9] (README, mrt_common.conditioning_block).
auto tCfgTokens = test("EDSL/LM/Depthformer/cfgTokens") = []
{
    check(Depthformer::cfgToken(3.f, 0.2f, 40) == 27, "musiccoca 3");
    check(Depthformer::cfgToken(1.f, 0.2f, 40) == 17, "notes 1");
    check(Depthformer::cfgToken(1.f, 1.f, 8) == 9, "drums 1");
    check(Depthformer::cfgToken(-5.f, 0.2f, 40) == 7, "clamped low");
    check(Depthformer::cfgToken(100.f, 0.2f, 40) == 47, "clamped high");
    check(Depthformer::cfgToken(100.f, 1.f, 8) == 15, "drums clamped high");

    auto conditioning = Depthformer::Conditioning {};
    int raw[12] = {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};
    conditioning.setMusicCoCa(raw, 6);
    check(conditioning.tokens[0] == 686 && conditioning.tokens[5] == 1017, "musiccoca + 7");
    check(conditioning.tokens[6] == 6 && conditioning.tokens[11] == 6, "masked tail");
    check(conditioning.tokens[12] == 6 && conditioning.tokens[140] == 6, "notes, drums masked");
};

// The whole step against the Python MLX model's greedy run
// (Tools/Reference/make_reference.py, bit-exact with the shipped .mlxfn):
// 20 frames from a fresh state, every intermediate it recorded.
auto tGreedyMatchesReference = test("EDSL/LM/Depthformer/greedyMatchesReference") = []
{
    auto files = LMFiles {};

    if (!hasDevice() || !files.present())
    {
        std::printf("    skipped: needs a GPU and %s, %s\n", files.weights.c_str(), files.reference.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    check(weights.isValid(), weights.error());
    check(reference.isValid(), reference.error());

    auto conditioning = conditioningOf(reference);
    auto ids = Depthformer::encoderIds(conditioning);
    auto expectedIds = reference.data<std::int32_t>("conditioning_ids");

    for (auto i = 0; i < Depthformer::encoderChannels; ++i)
        check(ids[(std::size_t) i] == expectedIds[(std::size_t) i], "conditioning id " + std::to_string(i));

    auto model = Depthformer {weights};
    auto sampling = Depthformer::Sampling {.temperature = 0.f, .topK = 1};

    auto frames = (int) reference.tensor("tokens.unique_all").shape[0];
    auto captured = (int) reference.tensor("temporal.layers.0.out").shape[0];
    auto expectedTokens = reference.data<std::int32_t>("tokens.unique_all");

    auto encoderOut = referenceFloats(reference, "encoder.out");
    auto temporalIn = referenceFloats(reference, "temporal.out.input");
    auto temporalOut = referenceFloats(reference, "temporal.out");
    auto selfOut = referenceFloats(reference, "temporal.layers.0.self_attn_residual_out");
    auto crossOut = referenceFloats(reference, "temporal.layers.0.cross_attn_residual_out");
    auto ffnOut = referenceFloats(reference, "temporal.layers.0.ffn_residual_out");
    auto depthInput = referenceFloats(reference, "depth.input");
    auto depthHidden = referenceFloats(reference, "depth.hidden");
    auto logits = referenceFloats(reference, "depth.logits_window");
    auto layerOuts = Vector<Vector<float>>();

    for (auto l = 0; l < 12; ++l)
        layerOuts.push_back(referenceFloats(reference, "temporal.layers." + std::to_string(l) + ".out"));

    auto cEncoder = ReferenceComparison {"encoder.out"};
    auto cTemporalIn = ReferenceComparison {"temporal.out.input (first 3)"};
    auto cSelf = ReferenceComparison {"layer 0 self_attn residual (3)"};
    auto cCross = ReferenceComparison {"layer 0 cross_attn residual (3)"};
    auto cFfn = ReferenceComparison {"layer 0 ffn residual (3)"};
    auto cLayers = Vector<ReferenceComparison>();

    for (auto l = 0; l < 12; ++l)
        cLayers.push_back(ReferenceComparison {"temporal.layers." + std::to_string(l) + ".out (3)"});

    auto cTemporalOut = ReferenceComparison {"temporal.out"};
    auto cDepthInput = ReferenceComparison {"depth.input"};
    auto cDepthHidden = ReferenceComparison {"depth.hidden"};
    auto cLogits = ReferenceComparison {"depth.logits_window"};

    auto exactFrames = 0;
    auto matchingTokens = 0;
    auto firstDivergentFrame = -1;
    auto firstDivergentLevel = -1;

    for (auto f = 0; f < frames; ++f)
    {
        model.setCapture(f < captured);

        std::int32_t unique[12];
        model.step(conditioning, sampling, unique);

        cEncoder.add(model.read(Tap::EncoderOut), encoderOut, f * 256, f);
        cTemporalOut.add(model.read(Tap::TemporalOut), temporalOut, f * 1024, f);
        cDepthInput.add(model.read(Tap::DepthInput), depthInput, f * 12 * 1024, f);
        cDepthHidden.add(model.read(Tap::DepthHidden), depthHidden, f * 12 * 768, f);
        cLogits.add(model.read(Tap::DepthLogits), logits, f * 12 * 1024, f);

        // Where in the depth loop a frame first differs, level by level.
        if (std::getenv("MAGNETA_DEPTH_DETAIL") != nullptr)
        {
            auto in = model.read(Tap::DepthInput);
            auto hid = model.read(Tap::DepthHidden);
            auto lg = model.read(Tap::DepthLogits);
            std::printf("    frame %d differing per level (input/hidden/logits):", f);

            for (auto l = 0; l < 12; ++l)
            {
                auto count = [&](const Vector<float>& a, const Vector<float>& e, int width)
                {
                    auto n = 0;

                    for (auto i = 0; i < width; ++i)
                        n += a[l * width + i] != e[(f * 12 + l) * width + i] ? 1 : 0;

                    return n;
                };

                std::printf(" %d/%d/%d", count(in, depthInput, 1024), count(hid, depthHidden, 768), count(lg, logits, 1024));
            }

            std::printf("\n");
        }

        if (f < captured)
        {
            cTemporalIn.add(model.read(Tap::TemporalInput), temporalIn, f * 1024, f);
            cSelf.add(model.read(Tap::Layer0SelfAttn), selfOut, f * 1024, f);
            cCross.add(model.read(Tap::Layer0CrossAttn), crossOut, f * 1024, f);
            cFfn.add(model.read(Tap::Layer0Ffn), ffnOut, f * 1024, f);
            auto layers = model.read(Tap::TemporalLayers);

            for (auto l = 0; l < 12; ++l)
            {
                auto one = Vector<float>();

                for (auto i = 0; i < 1024; ++i)
                    one.push_back(layers[l * 1024 + i]);

                cLayers[l].add(one, layerOuts[l], f * 1024, f);
            }
        }

        auto exact = true;

        for (auto l = 0; l < 12; ++l)
        {
            auto same = unique[l] == expectedTokens[(std::size_t) (f * 12 + l)];
            matchingTokens += same ? 1 : 0;
            exact = exact && same;

            if (!same && firstDivergentFrame < 0)
            {
                firstDivergentFrame = f;
                firstDivergentLevel = l;
            }
        }

        exactFrames += exact ? 1 : 0;
        std::printf("    frame %2d: %s", f, exact ? "exact  " : "DIFFERS");

        for (auto l = 0; l < 12; ++l)
            std::printf(" %d", (unique[l] - 6) % 1024);

        std::printf("\n");
    }

    std::printf("    tokens: %d/%d frames exact, %d/%d tokens match", exactFrames, frames, matchingTokens, frames * 12);

    if (firstDivergentFrame >= 0)
        std::printf(", first divergence frame %d level %d", firstDivergentFrame, firstDivergentLevel);

    std::printf("\n");

    for (const auto* c: {&cEncoder, &cTemporalIn, &cSelf, &cCross, &cFfn})
        c->print();

    for (const auto& c: cLayers)
        c.print();

    for (const auto* c: {&cTemporalOut, &cDepthInput, &cDepthHidden, &cLogits})
        c->print();

    check(exactFrames == frames, "every greedy frame's 12 tokens match the reference");
};

// Debugging aid, run only with MAGNETA_PROBE_FILE naming a safetensors of
// frame 0's per-op intermediates, "L{layer}.p{probe}" in Depthformer's probe
// order (from an emulation of the MLX graph): how many elements of each op of
// each temporal layer differ, to find the op where a first one-ulp
// difference appears.
auto tProbeLayers = test("EDSL/LM/Depthformer/probeLayers") = []
{
    auto files = LMFiles {};
    const auto* probePath = std::getenv("MAGNETA_PROBE_FILE");

    if (probePath == nullptr || !hasDevice() || !files.weightsPresent())
        return;

    auto weights = SafeTensorsFile {files.weights};
    auto probes = SafeTensorsFile {probePath};
    check(probes.isValid(), probes.error());
    auto reference = SafeTensorsFile {files.reference};
    auto conditioning = conditioningOf(reference);
    auto model = Depthformer {weights};

    for (auto layer = 0; layer < 12; ++layer)
    {
        model.reset();
        model.setProbeLayer(layer);
        std::int32_t unique[12];
        model.step(conditioning, {.temperature = 0.f, .topK = 1}, unique);
        std::printf("    layer %2d:", layer);

        for (auto i = 0; i < Depthformer::probeCount; ++i)
        {
            auto actual = model.readProbe(i);
            auto expected = probes.data<float>("L" + std::to_string(layer) + ".p" + std::to_string(i));
            auto n = 0;

            for (std::size_t k = 0; k < expected.size(); ++k)
                n += actual[(int) k] != expected[k] ? 1 : 0;

            std::printf(" %d", n);
        }

        std::printf("\n");
    }
};

// Sampled mode (temperature 1.3, top_k 40, as the codec reference's run): no
// reference to match (the noise is ours), so only that the codes are in
// range, consistent with the ids, and vary.
// Long-run parity, tokens only: make_reference.py --lm-frames 120's greedy
// run (itself bit-exact with the shipped .mlxfn's audio), well past the
// temporal KV rings wrapping at 42 frames. On a Device of the test's own, as
// the engine's inference thread runs it, and with the file's 256-byte aligned
// matrices bound in place.
auto tGreedyLongRun = test("EDSL/LM/Depthformer/greedyLongRunMatchesReference") = []
{
    auto files = LMFiles {};
    const auto referencePath = edslDataPath("reference/lm_greedy_long_q8.safetensors");

    if (!hasDevice() || !files.weightsPresent() || !std::filesystem::exists(referencePath))
    {
        std::printf("    skipped: needs a GPU, %s and %s (make_reference.py --lm-frames 120)\n",
                    files.weights.c_str(),
                    referencePath.c_str());
        return;
    }

    auto device = eacp::GPU::Device {};
    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {referencePath};
    check(weights.isValid(), weights.error());
    check(reference.isValid(), reference.error());

    auto model = Depthformer {weights, device};
    check(model.alignedCopyCount() == 0, "every matrix bound where it lies");
    std::printf("    aligned copies %d, loader copies %d\n", model.alignedCopyCount(), weights.copiedTensorCount());

    auto conditioning = conditioningOf(reference);
    auto sampling = Depthformer::Sampling {.temperature = 0.f, .topK = 1};
    auto frames = (int) reference.tensor("tokens.unique_all").shape[0];
    auto expected = reference.data<std::int32_t>("tokens.unique_all");
    auto matchingFrames = 0;
    auto firstMismatch = -1;

    // Diagnostics: MAGNETA_LONG_PROBE names a file of per-frame captures of
    // the same run's first frames — float32 temporal.out, depth.hidden,
    // depth.logits_window and optionally temporal.layers.{0..11}.out and
    // temporal.layers.0.*_residual_out, as make_reference.py's Recorder stacks
    // them (instrument_lm + python_run(capture_frames=N), saved whole).
    const auto* probePath = std::getenv("MAGNETA_LONG_PROBE");
    auto probe = std::optional<SafeTensorsFile> {};
    auto probeFrames = 0;
    ReferenceComparison cTemporal {"temporal.out"}, cHidden {"depth.hidden"}, cLogits {"depth.logits_window"};
    Vector<float> pTemporal, pHidden, pLogits;

    if (probePath && *probePath)
    {
        probe.emplace(probePath);
        check(probe->isValid(), probe->error());
        probeFrames = (int) probe->tensor("depth.logits_window").shape[0];
        pTemporal = referenceFloats(*probe, "temporal.out");
        pHidden = referenceFloats(*probe, "depth.hidden");
        pLogits = referenceFloats(*probe, "depth.logits_window");
    }

    auto cLayers = std::vector<ReferenceComparison>();
    auto pLayers = std::vector<Vector<float>>();

    if (probe && probe->find("temporal.layers.0.out") != nullptr)
    {
        for (auto l = 0; l < 12; ++l)
        {
            cLayers.push_back({"temporal.layers." + std::to_string(l) + ".out"});
            pLayers.push_back(referenceFloats(*probe, "temporal.layers." + std::to_string(l) + ".out"));
        }

        for (const auto* name: {"self_attn", "cross_attn", "ffn"})
        {
            cLayers.push_back({std::string {"layer 0 "} + name});
            pLayers.push_back(referenceFloats(*probe, std::string {"temporal.layers.0."} + name + "_residual_out"));
        }
    }

    for (auto f = 0; f < frames; ++f)
    {
        model.setCapture(f < probeFrames && !cLayers.empty());

        std::int32_t unique[12];
        model.step(conditioning, sampling, unique);

        if (f < probeFrames && !cLayers.empty())
        {
            auto layers = model.read(Tap::TemporalLayers);

            for (auto l = 0; l < 12; ++l)
            {
                auto one = Vector<float>();
                one.resize(1024);
                std::copy(layers.begin() + l * 1024, layers.begin() + (l + 1) * 1024, one.begin());
                cLayers[(size_t) l].add(one, pLayers[(size_t) l], f * 1024, f);
            }

            cLayers[12].add(model.read(Tap::Layer0SelfAttn), pLayers[12], f * 1024, f);
            cLayers[13].add(model.read(Tap::Layer0CrossAttn), pLayers[13], f * 1024, f);
            cLayers[14].add(model.read(Tap::Layer0Ffn), pLayers[14], f * 1024, f);
        }

        if (f < probeFrames)
        {
            cTemporal.add(model.read(Tap::TemporalOut), pTemporal, f * 1024, f);
            cHidden.add(model.read(Tap::DepthHidden), pHidden, f * 12 * 768, f);
            cLogits.add(model.read(Tap::DepthLogits), pLogits, f * 12 * 1024, f);
        }

        auto equal = std::equal(unique, unique + 12, expected.begin() + (long) f * 12);
        matchingFrames += equal ? 1 : 0;

        if (!equal && firstMismatch < 0)
            firstMismatch = f;
    }

    if (probeFrames > 0)
    {
        cTemporal.print();
        cHidden.print();
        cLogits.print();

        for (const auto& c: cLayers)
            c.print();
    }

    std::printf("    %d/%d frames match, first mismatch %d\n", matchingFrames, frames, firstMismatch);
    check(frames >= 100, "a run past the ring wrap");
    check(matchingFrames == frames, "every frame's tokens");
};

auto tSampledSmoke = test("EDSL/LM/Depthformer/sampledSmoke") = []
{
    auto files = LMFiles {};

    if (!hasDevice() || !files.weightsPresent())
    {
        std::printf("    skipped: needs a GPU and %s\n", files.weights.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    check(weights.isValid(), weights.error());

    auto model = Depthformer {weights};
    auto conditioning = Depthformer::Conditioning {};
    int raw[12] = {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};
    conditioning.setMusicCoCa(raw);

    auto sampling = Depthformer::Sampling {.temperature = 1.3f, .topK = 40};
    auto seen = std::set<int>();
    auto framesSeen = std::set<std::vector<int>>();
    constexpr auto frames = 25;

    model.reset(1234);

    for (auto f = 0; f < frames; ++f)
    {
        std::int32_t unique[12], codes[12];
        model.step(conditioning, sampling, unique, codes);
        auto frame = std::vector<int>();

        for (auto l = 0; l < 12; ++l)
        {
            check(codes[l] >= 0 && codes[l] < 1024, "code in range");
            check(unique[l] == 6 + l * 1024 + codes[l], "unique id is 6 + level * 1024 + code");
            seen.insert(unique[l]);
            frame.push_back(codes[l]);
        }

        framesSeen.insert(frame);

        if (f < 3)
        {
            std::printf("    frame %d:", f);

            for (auto c: frame)
                std::printf(" %d", c);

            std::printf("\n");
        }
    }

    std::printf("    %zu distinct ids over %d frames, %zu distinct frames\n", seen.size(), frames, framesSeen.size());
    check(framesSeen.size() > (std::size_t) frames / 2, "frames vary");
    check(seen.size() > 100, "ids vary");

    // The same seed reproduces the same frames; forcing pins a level.
    model.reset(1234);
    std::int32_t first[12], again[12];
    model.step(conditioning, sampling, first);
    model.reset(1234);
    model.step(conditioning, sampling, again);
    check(std::equal(first, first + 12, again), "reset(seed) reproduces");

    std::int32_t forced[12];
    std::fill(forced, forced + 12, Depthformer::noForcedToken);
    forced[0] = 6 + 7;
    forced[5] = 6 + 5 * 1024 + 1000;
    model.step(conditioning, sampling, again, {}, forced);
    check(again[0] == forced[0] && again[5] == forced[5], "forced levels");
};

// saveState() / loadState(): past the KV rings' wrap, sampled (so the noise
// generator is in the state too), the frames after a load are the frames
// after the save, in the same model and in a second one.
auto tStateRoundTrip = test("EDSL/LM/Depthformer/stateRoundTrip") = []
{
    auto files = LMFiles {};

    if (!hasDevice() || !files.weightsPresent())
    {
        std::printf("    skipped: needs a GPU and %s\n", files.weights.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto model = Depthformer {weights};
    auto conditioning = Depthformer::Conditioning {};
    int raw[12] = {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};
    conditioning.setMusicCoCa(raw, 6);
    const auto sampling = Depthformer::Sampling {.temperature = 1.1f, .topK = 50};

    auto run = [&](Depthformer& m, int frames)
    {
        auto all = std::vector<std::int32_t> {};

        for (auto f = 0; f < frames; ++f)
        {
            std::int32_t unique[12];
            m.step(conditioning, sampling, unique);
            all.insert(all.end(), unique, unique + 12);
        }

        return all;
    };

    model.reset(5);
    run(model, 50);
    const auto saved = model.saveState();
    check(model.stepCount() == 50);
    std::printf("    a state is %zu bytes\n", saved.size());

    const auto after = run(model, 12);

    auto error = std::string {};
    check(model.loadState(saved, error), error);
    check(model.stepCount() == 50);
    check(run(model, 12) == after, "the same model continues alike");

    auto other = Depthformer {weights};
    check(other.loadState(saved, error), error);
    check(run(other, 12) == after, "a second model continues alike");

    auto truncated = saved;
    truncated.resize(saved.size() / 2);
    check(!other.loadState(truncated, error) && !error.empty(), "a cut state is refused");
    check(!other.loadState(std::vector<std::uint8_t>(64, 0), error), "garbage is refused");
};

// advance() is a forced step without the depth loop: N-1 advances and
// setPreviousCodes() leave the model where forced step()s through the same
// codes do, so the free-running frames after them are identical.
auto tAdvanceMatchesForcedSteps = test("EDSL/LM/Depthformer/advanceMatchesForcedSteps") = []
{
    auto files = LMFiles {};

    if (!hasDevice() || !files.weightsPresent())
    {
        std::printf("    skipped: needs a GPU and %s\n", files.weights.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto prefilled = Depthformer {weights};
    auto forcedModel = Depthformer {weights};
    auto conditioning = Depthformer::Conditioning {}; // all masked, as a prefill
    const auto greedy = Depthformer::Sampling {.temperature = 0.f, .topK = 1};

    // Codes to force: what the model itself plays from a style, 60 frames
    // (past the ring wrap).
    auto styled = Depthformer::Conditioning {};
    int raw[12] = {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};
    styled.setMusicCoCa(raw, 6);
    constexpr auto frames = 60;
    auto codes = std::vector<std::int32_t>((size_t) frames * 12);
    prefilled.reset();

    for (auto f = 0; f < frames; ++f)
    {
        std::int32_t unique[12];
        prefilled.step(styled, greedy, unique, std::span {codes}.subspan((size_t) f * 12, 12));
    }

    auto span = std::span<const std::int32_t> {codes};

    prefilled.reset();

    for (auto f = 0; f + 1 < frames; ++f)
        prefilled.advance(conditioning, span.subspan((size_t) f * 12, 12));

    prefilled.setPreviousCodes(span.subspan((size_t) (frames - 1) * 12, 12));

    forcedModel.reset();
    forcedModel.setPreviousCodes(span.subspan(0, 12));

    for (auto f = 1; f < frames; ++f)
    {
        std::int32_t forced[12], unique[12];

        for (auto l = 0; l < 12; ++l)
            forced[l] = 6 + l * 1024 + codes[(size_t) f * 12 + (size_t) l];

        forcedModel.step(conditioning, greedy, unique, {}, forced);
    }

    check(prefilled.stepCount() == forcedModel.stepCount());

    auto same = 0;

    for (auto f = 0; f < 20; ++f)
    {
        std::int32_t a[12], b[12];
        prefilled.step(styled, greedy, a);
        forcedModel.step(styled, greedy, b);
        same += std::equal(a, a + 12, b) ? 1 : 0;
    }

    std::printf("    %d of 20 frames after a 60-frame prefill agree\n", same);
    check(same == 20);
};

// Per-frame cost: wall (encode + commit + wait + readback), the command
// buffer's GPU time, and with three timed passes the encoder / temporal /
// depth split. Greedy and sampled (top_k 40).
auto tTiming = test("EDSL/LM/Depthformer/timing") = []
{
    auto files = LMFiles {};

    if (!hasDevice() || !files.weightsPresent())
    {
        std::printf("    skipped: needs a GPU and %s\n", files.weights.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto model = Depthformer {weights};
    auto conditioning = Depthformer::Conditioning {};
    int raw[12] = {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};
    conditioning.setMusicCoCa(raw);

    auto run = [&](const char* name, Depthformer::Sampling sampling, bool timed)
    {
        model.reset(7);
        model.setTimedPasses(timed);
        constexpr auto warmup = 5;
        constexpr auto frames = 60;
        double wall = 0, gpu = 0, encode = 0, enc = 0, temporal = 0, depth = 0;
        double bestWall = 1e9, bestGpu = 1e9, worstWall = 0;

        for (auto f = 0; f < warmup + frames; ++f)
        {
            std::int32_t unique[12];
            model.step(conditioning, sampling, unique);

            if (f < warmup)
                continue;

            const auto& s = model.lastStats();
            wall += s.wallMilliseconds;
            gpu += s.gpuMilliseconds;
            encode += s.encodeMilliseconds;
            enc += s.encoderMilliseconds;
            temporal += s.temporalMilliseconds;
            depth += s.depthMilliseconds;
            bestWall = std::min(bestWall, s.wallMilliseconds);
            worstWall = std::max(worstWall, s.wallMilliseconds);
            bestGpu = std::min(bestGpu, s.gpuMilliseconds);
        }

        const auto& s = model.lastStats();
        std::printf("    %-22s wall %.3f ms (best %.3f, worst %.3f), GPU %.3f ms (best %.3f), CPU encode %.3f ms, "
                    "%d dispatches, %d command buffer(s)\n",
                    name,
                    wall / frames,
                    bestWall,
                    worstWall,
                    gpu / frames,
                    bestGpu,
                    encode / frames,
                    s.dispatches,
                    s.commandBuffers);

        if (timed)
            std::printf("    %-22s passes: encoder %.3f ms, temporal %.3f ms, depth %.3f ms\n",
                        "",
                        enc / frames,
                        temporal / frames,
                        depth / frames);
    };

    run("greedy", {.temperature = 0.f, .topK = 1}, false);
    run("sampled T1.3 k40", {.temperature = 1.3f, .topK = 40}, false);
    run("greedy, 3 passes", {.temperature = 0.f, .topK = 1}, true);
    run("sampled, 3 passes", {.temperature = 1.3f, .topK = 40}, true);
};
