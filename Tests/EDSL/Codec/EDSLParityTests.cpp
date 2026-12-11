#include "CodecTestSupport.h"

#include <MagnetaRT/EDSL/Codec/SpectroStreamEncoder.h>
#if MAGNETA_TEST_HAS_MAGENTART
#include <mlx/mlx.h>
#endif
#include <MagnetaRT/EDSL/Engine/DepthformerTokenSource.h>
#include <MagnetaRT/EDSL/Engine/EDSLEngine.h>
#include <MagnetaRT/EDSL/Engine/MusicCoCaEncoder.h>
#include <MagnetaRT/EDSL/Engine/NoteConditioning.h>
#include <MagnetaRT/EDSL/Engine/ReplayTokenSource.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <thread>

#if MAGNETA_TEST_HAS_MAGENTART
#include <magentart/mlx_engine.h>
#endif

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

// Parity of the EDSL engine's conditioning, prefill and prompt blending with
// magentart's MLXEngine, driven directly (greedy, so the tokens must match
// exactly), plus the engine-level context, reset and output-stage behaviour.

namespace
{
std::string describe(std::span<const std::int32_t> codes)
{
    auto text = std::string {};

    for (auto c: codes)
        text += std::to_string(c) + " ";

    return text;
}

bool haveLM()
{
    return hasDevice() && std::filesystem::exists(getDefaultDepthformerWeightsPath());
}

bool haveEngineWeights()
{
    return haveLM() && std::filesystem::exists(findEdslWeights({}));
}

bool haveMusicCoCa()
{
    return MusicCoCaEncoder::isAvailable()
           && std::filesystem::exists(std::filesystem::path {getDefaultModelPaths().resources}
                                      / "musiccoca" / "text_encoder.tflite");
}

template <typename Predicate>
bool waitFor(Predicate predicate, double seconds = 30.0)
{
    const auto giveUp = std::chrono::steady_clock::now()
                        + std::chrono::milliseconds((int) (seconds * 1000));

    while (!predicate())
    {
        if (std::chrono::steady_clock::now() > giveUp)
            return false;

        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    return true;
}

// Pulls `samples` per channel out of a running engine as fast as it makes
// them (content, not pacing), in device-sized blocks.
std::vector<float> renderSamples(Engine& engine, int samples, int block = 480)
{
    auto left = std::vector<float>((size_t) samples);
    auto right = std::vector<float>((size_t) samples);
    auto got = 0;
    const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(60);

    while (got < samples && std::chrono::steady_clock::now() < giveUp)
    {
        const auto count = std::min(block, samples - got);

        if (engine.getMetrics().bufferedSamples < count)
        {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        engine.render(left.data() + got, right.data() + got, count);
        got += count;
    }

    auto interleaved = std::vector<float>((size_t) samples * 2);

    for (auto i = 0; i < samples; ++i)
    {
        interleaved[(size_t) (2 * i)] = left[(size_t) i];
        interleaved[(size_t) (2 * i + 1)] = right[(size_t) i];
    }

    return interleaved;
}

double maxDifference(const std::vector<float>& a, const std::vector<float>& b, size_t from = 0)
{
    if (a.size() != b.size())
        return 1e30;

    auto worst = 0.0;

    for (auto i = from; i < a.size(); ++i)
        worst = std::max(worst, (double) std::abs(a[i] - b[i]));

    return worst;
}

constexpr auto frameSamples = SpectroStreamDecoder::samplesPerFrame;
const StyleTokens testStyle {679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981};

#if MAGNETA_TEST_HAS_MAGENTART
// magentart's MLXEngine on the shipped graph, greedy, conditioned on
// testStyle through its "musiccoca:" override.
struct Magentart
{
    magentart::core::MLXEngine engine;
    bool ok = false;

    Magentart()
    {
        const auto paths = getDefaultModelPaths();
        const auto model = findModelFile(paths.model);

        if (model.empty() || !engine.init_assets(paths.resources.c_str())
            || !engine.load_model(model.c_str()))
            return;

        engine.set_temperature(0.f);
        engine.set_top_k(50);
        setStyle(testStyle);
        ok = true;
    }

    void setSampling(const Sampling& s)
    {
        engine.set_temperature(s.temperature);
        engine.set_top_k(s.topK);
        engine.set_cfg_musiccoca(s.guidance);
        engine.set_cfg_notes(s.noteGuidance);
        engine.set_cfg_drums(s.drumGuidance);
    }

    bool settled() const
    {
        return engine.get_text_encoder_status() != 1 && engine.get_quantizer_status() != 1;
    }

    bool waitSettled()
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        auto ok = waitFor([&] { return settled(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        return ok && waitFor([&] { return settled(); });
    }

    void setStyle(const StyleTokens& tokens)
    {
        auto text = std::string {"musiccoca:"};

        for (auto i = 0; i < styleTokenCount; ++i)
            text += (i ? "," : "") + std::to_string(tokens[(size_t) i]);

        engine.set_text_prompt(text);
        waitSettled();
    }

    FrameCodes frame()
    {
        static float left[frameSamples], right[frameSamples];
        auto codes = FrameCodes {};
        engine.generate_frame(left, right, codes.data());
        return codes;
    }
};
#endif

// The EDSL token source on the shared device, conditioned like the engine.
struct EdslSource
{
    DepthformerTokenSource source;
    bool ok = false;

    EdslSource()
    {
        ok = source.prepare(eacp::GPU::Device::shared()).ok;
    }

    FrameCodes frame(const FrameControls& controls)
    {
        auto codes = FrameCodes {};
        source.nextFrame(controls, codes);
        return codes;
    }
};
} // namespace

// ---- Notes -----------------------------------------------------------------

// The piano roll as populate_condition_tokens writes it, on hand-made cases.
auto tNoteConditions = test("EDSL/Engine/Notes/conditions") = []
{
    auto tracker = NoteTracker {};
    auto generation = Generation {};

    auto conditions = makeNoteConditions(tracker, generation);
    check(conditions == maskedNoteConditions(), "nothing held: all masked");

    // Mask mode, width 0: the held note is 7 + 3, every other pitch masked.
    tracker.noteOn(60);
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[60] == 10 && conditions[59] == 6 && conditions[61] == 6);
    check(conditions[128] == 6, "drums masked");

    // Unmask mode, width 2: onset 7 + 2 on the first frame, 7 + 1 after; the
    // neighbours within 2 are off (7).
    generation.onsetMode = OnsetMode::Unmask;
    generation.unmaskWidth = 2;
    generation.drumless = true;
    tracker.noteOn(64);
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[64] == 9, "onset");
    check(conditions[60] == 8, "continuation");
    check(conditions[58] == 7 && conditions[62] == 7 && conditions[66] == 7);
    check(conditions[57] == 6 && conditions[67] == 6);
    check(conditions[128] == 7, "drumless: drums off");

    // Pressed and released between two frames: one frame still sees the onset.
    tracker.noteOn(72);
    tracker.noteOff(72);
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[72] == 9, "the latched onset is seen once");
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[72] == 6, "then the note is gone");

    // Solo: every pitch written, off = 7.
    generation.unmaskWidth = unmaskWidthSolo;
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[0] == 7 && conditions[127] == 7 && conditions[64] == 8);

    tracker.noteOff(60);
    tracker.noteOff(64);
    conditions = makeNoteConditions(tracker, generation);
    check(conditions[60] == 7 && conditions[64] == 7);

    check(makePrefillNoteConditions(true)[128] == 7 && makePrefillNoteConditions(false)[128] == 6);
};

// Notes through the Depthformer against magentart's MLXEngine: the same
// MIDI events at the same frames, greedy, every frame's tokens identical.
auto tNotesMatchMagentart = test("EDSL/Engine/Notes/matchMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    if (!haveLM() || !haveMusicCoCa())
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and the MusicCoCa assets\n");
        return;
    }

    auto reference = Magentart {};
    auto edsl = EdslSource {};
    check(reference.ok, "magentart loaded");
    check(edsl.ok, "the EDSL source loaded");

    if (!reference.ok || !edsl.ok)
        return;

    struct Case
    {
        const char* name;
        Generation generation;
    };

    auto unmask = Generation {};
    unmask.unmaskWidth = 2;
    unmask.onsetMode = OnsetMode::Unmask;
    unmask.drumless = true;

    auto solo = Generation {};
    solo.unmaskWidth = unmaskWidthSolo;

    auto sampling = Sampling {};
    sampling.temperature = 0.f;
    sampling.noteGuidance = 3.f;
    reference.setSampling(sampling);

    for (const auto& c: {Case {"width 2, unmask onsets, drumless", unmask},
                         Case {"solo, mask onsets", solo}})
    {
        reference.engine.set_unmask_width(c.generation.unmaskWidth);
        reference.engine.set_onset_mode((int) c.generation.onsetMode);
        reference.engine.set_drumless(c.generation.drumless);
        reference.engine.reset_state();
        edsl.source.reset();

        auto tracker = NoteTracker {};
        auto events = [&](int frame)
        {
            auto on = [&](int n)
            {
                tracker.noteOn(n);
                reference.engine.set_note_on(n);
            };
            auto off = [&](int n)
            {
                tracker.noteOff(n);
                reference.engine.set_note_off(n);
            };

            if (frame == 0)
            {
                on(60);
                on(64);
            }
            if (frame == 5)
                on(67);
            if (frame == 8)
                off(60);
            if (frame == 12)
            {
                on(72);
                off(72);
            }
            if (frame == 20)
            {
                off(64);
                off(67);
            }
        };

        constexpr auto frames = 30;
        auto matched = 0;

        for (auto f = 0; f < frames; ++f)
        {
            events(f);

            auto controls = FrameControls {};
            controls.sampling = sampling;
            controls.hasStyle = true;
            controls.style = testStyle;
            controls.notes = makeNoteConditions(tracker, c.generation);

            const auto mine = edsl.frame(controls);
            const auto theirs = reference.frame();
            if (mine != theirs && matched == f)
                std::printf("    frame %d differs\n      edsl:      %s\n      magentart: %s\n",
                            f,
                            describe(mine).c_str(),
                            describe(theirs).c_str());

            matched += mine == theirs ? 1 : 0;
        }

        std::printf("    %s: %d of %d frames identical\n", c.name, matched, frames);
        check(matched == frames, c.name);
    }
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};

// ---- Prefill ---------------------------------------------------------------

// Teacher-forced prefill against magentart's prefill_state_from_tokens, the
// path prefill_silence and audio prefill reduce to: the silent codes (as
// prefill_silence feeds them, style masked) and real music (the reference's
// recorded codes), then free-running greedy frames.
auto tPrefillMatchesMagentart = test("EDSL/Engine/Prefill/matchesMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    if (!haveLM() || !haveMusicCoCa())
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and the MusicCoCa assets\n");
        return;
    }

    auto reference = Magentart {};
    auto edsl = EdslSource {};
    check(reference.ok && edsl.ok, "both models loaded");

    if (!reference.ok || !edsl.ok)
        return;

    auto sampling = Sampling {};
    sampling.temperature = 0.f;
    reference.setSampling(sampling);
    reference.engine.set_unmask_width(0);
    reference.engine.set_onset_mode(0);
    reference.engine.set_drumless(false);

    auto silent = std::vector<std::int32_t> {};

    for (auto f = 0; f < 120; ++f)
        silent.insert(silent.end(), silentCodes.begin(), silentCodes.end());

    auto music = std::vector<std::int32_t> {};

    if (const auto path = getDefaultReplayCodesPath(); std::filesystem::exists(path))
    {
        auto file = SafeTensorsFile {path};
        auto codes = file.data<std::int32_t>("codec.codes");
        music.assign(codes.begin(), codes.end());
    }

    struct Case
    {
        const char* name;
        const std::vector<std::int32_t>* codes;
        bool maskStyle;
    };

    for (const auto& c: {Case {"120 silent frames, style masked", &silent, true},
                         Case {"recorded music, style kept", &music, false}})
    {
        if (c.codes->empty())
            continue;

        const auto frames = (int) (c.codes->size() / 12);

        // A prefill checkpoints magentart's reset target: back to the
        // factory state, where the EDSL source starts.
        reference.engine.reset_to_factory();
        check(reference.engine.prefill_state_from_tokens(
                  c.codes->data(), frames, nullptr, nullptr, nullptr, c.maskStyle),
              "magentart prefilled");

        edsl.source.reset();
        auto prefillControls = FrameControls {};
        prefillControls.sampling = sampling;
        prefillControls.hasStyle = true;
        prefillControls.style = testStyle;
        prefillControls.maskStyle = c.maskStyle;
        prefillControls.notes = makePrefillNoteConditions(false);
        check(edsl.source.prefill(*c.codes, prefillControls), "EDSL prefilled");

        auto controls = FrameControls {};
        controls.sampling = sampling;
        controls.hasStyle = true;
        controls.style = testStyle;

        constexpr auto after = 25;
        auto matched = 0;

        for (auto f = 0; f < after; ++f)
        {
            const auto mine = edsl.frame(controls);
            const auto theirs = reference.frame();

            if (mine != theirs && matched == f)
                std::printf("    frame %d differs\n      edsl:      %s\n      magentart: %s\n",
                            f,
                            describe(mine).c_str(),
                            describe(theirs).c_str());

            matched += mine == theirs ? 1 : 0;
        }

        std::printf("    %s (%d frames): %d of %d frames after it identical\n",
                    c.name,
                    frames,
                    matched,
                    after);
        check(matched == after, c.name);
    }
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};

// Audio prefill end to end against magentart's prefill_state, as
// RealtimeRunner calls it (trim 25 / 25, style kept): magentart through
// spectrostream_encoder.mlxfn, the EDSL side through SpectroStreamEncoder and
// the teacher-forced prefill EDSLEngine::prefillAudio runs, from the factory
// state on both; then free-running greedy frames, which must be identical.
// The clip is Tools/Reference's encoder test clip (12 s of the model's music),
// and the same repeated to 28 s (see the note there for what is compared).
auto tAudioPrefillMatchesMagentart = test("EDSL/Engine/Prefill/audioMatchesMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    const auto encoderGraph = findPrefillEncoder(getDefaultModelPaths());
    const auto clipPath = (std::filesystem::path {getEdslDirectory()} / "reference"
                           / "encoder_reference.safetensors")
                              .string();

    if (!haveLM() || !haveMusicCoCa() || encoderGraph.empty()
        || !std::filesystem::exists(getEdslEncoderWeightsPath())
        || !std::filesystem::exists(clipPath))
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and encoder, the MusicCoCa "
                    "assets, %s and %s\n",
                    prefillEncoderName,
                    clipPath.c_str());
        return;
    }

    auto reference = Magentart {};
    auto edsl = EdslSource {};
    check(reference.ok && edsl.ok, "both models loaded");
    check(reference.engine.load_prefill_model(encoderGraph.c_str(), nullptr),
          "magentart loaded the encoder graph");

    if (!reference.ok || !edsl.ok)
        return;

    auto sampling = Sampling {};
    sampling.temperature = 0.f;
    reference.setSampling(sampling);
    reference.engine.set_unmask_width(0);
    reference.engine.set_onset_mode(0);
    reference.engine.set_drumless(false);

    auto clipFile = SafeTensorsFile {clipPath};
    auto clipData = clipFile.data<float>("audio");
    auto encoderWeights = SafeTensorsFile {getEdslEncoderWeightsPath()};
    auto encoder = SpectroStreamEncoder {encoderWeights};

    // The clip, and the clip repeated up to the 28 s prefill_state takes.
    auto tiled = std::vector<float>((size_t) prefillMaxSamples * 2);

    for (size_t i = 0; i < tiled.size(); ++i)
        tiled[i] = clipData[i % clipData.size()];

    auto clip = std::vector<float>(clipData.begin(), clipData.end());

    auto controls = FrameControls {};
    controls.sampling = sampling;
    controls.hasStyle = true;
    controls.style = testStyle;

    auto prefillControls = controls;
    prefillControls.maskStyle = false;
    prefillControls.notes = makePrefillNoteConditions(false);

    constexpr auto after = 25;

    // Greedy frames after both prefills; how many of them are identical.
    auto compareAfter = [&](const char* name)
    {
        auto matched = 0;

        for (auto f = 0; f < after; ++f)
        {
            const auto mine = edsl.frame(controls);
            const auto theirs = reference.frame();

            if (mine != theirs && matched == f)
                std::printf("    %s: frame %d differs\n      edsl:      %s\n      magentart: %s\n",
                            name,
                            f,
                            describe(mine).c_str(),
                            describe(theirs).c_str());

            matched += mine == theirs ? 1 : 0;
        }

        std::printf("    %s: %d of %d frames after the prefill identical\n", name, matched, after);
        return matched;
    };

    auto trim = [](const std::vector<std::int32_t>& codes)
    {
        return std::vector<std::int32_t>(codes.begin() + prefillTrimFrames * 12,
                                         codes.end() - prefillTrimFrames * 12);
    };

    // 1. End to end on the clip: magentart's own encoder and EDSL's give the
    //    same codes over the kept frames, so everything after is identical.
    {
        const auto frames = (int) (clip.size() / 2 / frameSamples);

        reference.engine.reset_to_factory();
        auto start = std::chrono::steady_clock::now();
        check(reference.engine.prefill_state(
                  clip.data(), frames * frameSamples, prefillTrimFrames, prefillTrimFrames,
                  nullptr, nullptr, nullptr, false),
              "magentart prefilled");
        const auto magentartMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();

        start = std::chrono::steady_clock::now();
        const auto trimmed = trim(encoder.encode(std::span<const float> {clip}, frames));
        const auto encodeMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();

        edsl.source.reset();
        start = std::chrono::steady_clock::now();
        check(edsl.source.prefill(trimmed, prefillControls), "EDSL prefilled");
        const auto prefillMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();

        std::printf("    %d frames: magentart prefill_state %.0f ms; EDSL encode %.0f ms + "
                    "teacher-forced %d frames %.0f ms\n",
                    frames,
                    magentartMs,
                    encodeMs,
                    (int) trimmed.size() / 12,
                    prefillMs);

        check(compareAfter("12 s clip") == after);
    }

    // 2. 28 s. The encoders agree on all but near ties: the EDSL one rounds
    //    differently from the graph's MLX convolutions, so a level whose two
    //    nearest codewords are within its f32 noise can pick the other (frame
    //    291 of the clip, levels 10 and 11). One code like that inside the
    //    context, and the greedy run after it can differ: the temporal stack's
    //    41-frame windows compound over its layers. So the codes are checked
    //    against the graph run directly, the LM part on the EDSL codes through
    //    magentart's prefill_state_from_tokens (the rest of prefill_state),
    //    and the end-to-end run is only reported.
    {
        namespace mx = mlx::core;
        const auto frames = prefillMaxSamples / frameSamples;
        const auto codes = encoder.encode(std::span<const float> {tiled}, frames);

        auto graph = mx::import_function(encoderGraph);
        auto waveform = mx::array(tiled.data(), {1, prefillMaxSamples, 2}, mx::float32);
        auto graphCodes = graph({waveform})[0];
        graphCodes = mx::astype(mx::slice(graphCodes, {0, 0, 0}, {1, frames, 12}), mx::int32);
        mx::eval(graphCodes);

        const auto* theirs = graphCodes.data<std::int32_t>();
        auto framesIdentical = 0;
        auto codesIdentical = 0;

        for (auto i = 0; i < frames * 12; ++i)
            codesIdentical += codes[(size_t) i] == theirs[i];

        for (auto f = 0; f < frames; ++f)
            framesIdentical +=
                std::equal(theirs + f * 12, theirs + f * 12 + 12, codes.begin() + f * 12);

        std::printf("    28 s: EDSL vs spectrostream_encoder.mlxfn codes: %d of %d frames, "
                    "%d of %d codes identical\n",
                    framesIdentical,
                    frames,
                    codesIdentical,
                    frames * 12);
        check(framesIdentical >= frames * 98 / 100, "the encoder codes match");

        const auto trimmed = trim(codes);

        reference.engine.reset_to_factory();
        check(reference.engine.prefill_state_from_tokens(
                  trimmed.data(), (int) trimmed.size() / 12, nullptr, nullptr, nullptr, false),
              "magentart prefilled from the codes");
        edsl.source.reset();
        check(edsl.source.prefill(trimmed, prefillControls), "EDSL prefilled");
        check(compareAfter("28 s, the EDSL codes on both") == after);

        reference.engine.reset_to_factory();
        check(reference.engine.prefill_state(tiled.data(),
                                             prefillMaxSamples,
                                             prefillTrimFrames,
                                             prefillTrimFrames,
                                             nullptr,
                                             nullptr,
                                             nullptr,
                                             false),
              "magentart prefilled");
        edsl.source.reset();
        check(edsl.source.prefill(trimmed, prefillControls), "EDSL prefilled");
        compareAfter("28 s end to end (not required)");
    }
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};

// The whole EDSLEngine after prefillAudio, played, against magentart driven
// as RealtimeRunner does after a fresh load: the same audio frame for frame.
auto tAudioPrefillEngine = test("EDSL/Engine/Prefill/audioEngineMatchesMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    const auto encoderGraph = findPrefillEncoder(getDefaultModelPaths());
    const auto clipPath = (std::filesystem::path {getEdslDirectory()} / "reference"
                           / "encoder_reference.safetensors")
                              .string();
    constexpr auto frames = 20;

    if (encoderGraph.empty() || !haveEngineWeights() || !haveMusicCoCa()
        || !std::filesystem::exists(getEdslEncoderWeightsPath())
        || !std::filesystem::exists(clipPath))
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and encoder, the MusicCoCa "
                    "assets, %s and %s\n",
                    prefillEncoderName,
                    clipPath.c_str());
        return;
    }

    auto clipFile = SafeTensorsFile {clipPath};
    auto clipData = clipFile.data<float>("audio");
    auto clip = std::vector<float>(clipData.begin(), clipData.end());
    const auto clipFrames = (int) (clip.size() / 2);

    // magentart as RealtimeRunner drives it from a fresh load: prefill_state,
    // then start's reset_state (back to the checkpoint) and frames.
    auto expected = std::vector<std::vector<float>> {};
    {
        auto reference = Magentart {};
        check(reference.ok, "magentart loaded");
        reference.engine.load_prefill_model(encoderGraph.c_str(), nullptr);
        auto sampling = Sampling {};
        sampling.temperature = 0.f;
        reference.setSampling(sampling);
        reference.engine.reset_to_factory();
        check(reference.engine.prefill_state(clip.data(), clipFrames, prefillTrimFrames,
                                             prefillTrimFrames, nullptr, nullptr, nullptr, false));
        reference.engine.reset_state();

        for (auto f = 0; f < frames + 1; ++f)
        {
            auto left = std::vector<float>(frameSamples), right = std::vector<float>(frameSamples);
            auto codes = FrameCodes {};
            reference.engine.generate_frame(left.data(), right.data(), codes.data());
            expected.push_back(left);
        }
    }

    auto engine = EDSLEngine {};
    engine.setPrompt("musiccoca:679,132,480,389,160,1010,254,533,156,85,874,981");
    auto sampling = Sampling {};
    sampling.temperature = 0.f;
    engine.setSampling(sampling);
    auto loaded = engine.load({});
    check(loaded.ok, loaded.error);

    if (!loaded.ok)
        return;

    waitFor([&] { return engine.getPromptState() == PromptState::Ready; });
    auto prefilled = engine.prefillAudio(clip.data(), clipFrames);
    check(prefilled.ok, prefilled.error);
    engine.start();
    const auto out = renderSamples(engine, frames * frameSamples);
    engine.stop();

    // Frame for frame, the third primed frame dropped as MagentaEngine plays
    // (see replaysReference); compared by correlation, since the output stage
    // scales and quantises. A different token anywhere shows as < 0.999.
    auto worst = 1.0;

    for (auto k = 0; k < frames; ++k)
    {
        const auto& y = expected[(size_t) (k < 2 ? k : k + 1)];
        auto xy = 0.0, xx = 0.0, yy = 0.0;

        for (auto i = 0; i < frameSamples; ++i)
        {
            const auto x = (double) out[(size_t) (2 * (k * frameSamples + i))];
            xy += x * y[(size_t) i];
            xx += x * x;
            yy += (double) y[(size_t) i] * y[(size_t) i];
        }

        worst = std::min(worst, xy / std::sqrt(xx * yy + 1e-30));
    }

    std::printf("    %d frames after the prefill: worst correlation with magentart %.6f\n",
                frames,
                worst);
    check(worst > 0.9999, "the engine plays what magentart does");
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};

// ---- Prompts ---------------------------------------------------------------

// Weighted text prompts, live re-weighting and an audio prompt, through the
// EDSL engine's prompt thread, against magentart's set_text_prompts and
// reblend_musiccoca_tokens: the same 12 style tokens every time.
auto tBlendMatchesMagentart = test("EDSL/Engine/Prompts/blendMatchesMagentart") = []
{
#if MAGNETA_TEST_HAS_MAGENTART
    const auto paths = getDefaultModelPaths();

    if (!hasDevice() || !haveMusicCoCa() || !std::filesystem::exists(findEdslWeights({}))
        || !std::filesystem::exists(getDefaultReplayCodesPath()))
    {
        std::printf("    skipped: needs a GPU, the MusicCoCa assets and the EDSL weights\n");
        return;
    }

    auto reference = Magentart {};
    check(reference.ok, "magentart loaded");

    // The replay source: the prompt machinery without the LM.
    auto engine = EDSLEngine {makeOwned<ReplayTokenSource>(getDefaultReplayCodesPath())};
    auto loadResult = engine.load(paths);
    check(loadResult.ok, loadResult.error);
    check(engine.canEncodePrompts(), engine.getPromptEncoderError());

    if (!reference.ok || !loadResult.ok || !engine.canEncodePrompts())
        return;

    auto capabilities = engine.getCapabilities();
    check(capabilities.textPrompts && capabilities.multiplePrompts && capabilities.liveReweighting);
    check(capabilities.perPromptState);

    const char* texts[] = {"ambient pads with sub bass", "fast techno drums", "solo jazz piano"};
    auto compare = [&](const char* what)
    {
        check(waitFor([&] { return engine.arePromptsSettled(); }), "the EDSL prompts settle");
        const auto mine = engine.getStyleTokens();
        const auto theirs = reference.engine.get_musiccoca_tokens();
        auto same = mine.has_value() && theirs.size() == (size_t) styleTokenCount;

        for (size_t i = 0; same && i < theirs.size(); ++i)
            same = theirs[i] == (*mine)[i];

        auto theirText = std::string {};

        for (auto t: theirs)
            theirText += std::to_string(t) + " ";

        std::printf("    %s\n      edsl:      %s\n      magentart: %s %s\n",
                    what,
                    mine ? describe(*mine).c_str() : "(none)",
                    theirText.c_str(),
                    same ? "(same)" : "(DIFFERENT)");
        check(same, what);
    };

    // Three weighted prompts.
    auto prompts = Prompts {};
    const float weights[] = {0.6f, 0.3f, 0.1f};

    for (auto i = 0; i < 3; ++i)
        prompts[(size_t) i] = {PromptKind::Text, texts[i], weights[i]};

    engine.setPrompts(prompts);
    check(engine.getPromptState(0) == PromptState::Encoding, "encoding on its thread");

    reference.engine.set_text_prompts({texts[0], texts[1], texts[2], "", "", ""},
                                      {0.6f, 0.3f, 0.1f, 0.f, 0.f, 0.f});
    reference.waitSettled();
    compare("3 prompts at 0.6 / 0.3 / 0.1");

    for (auto i = 0; i < 3; ++i)
        check(engine.getPromptState(i) == PromptState::Ready);

    check(engine.getPromptState(3) == PromptState::None);

    // Live re-weighting: no encode, the cached embeddings blended again.
    for (const auto& w: {PromptWeights {0.1f, 0.2f, 0.7f, 0.f, 0.f, 0.f},
                         PromptWeights {0.f, 1.f, 0.5f, 0.f, 0.f, 0.f},
                         PromptWeights {0.33f, 0.33f, 0.34f, 0.f, 0.f, 0.f}})
    {
        engine.setPromptWeights(w);
        check(reference.engine.reblend_musiccoca_tokens(w.data(), maxPrompts), "magentart re-blends");

        auto label = std::string {"re-weighted to "};

        for (auto i = 0; i < 3; ++i)
            label += std::to_string(w[(size_t) i]).substr(0, 4) + " ";

        compare(label.c_str());
    }

    // All weights 0: the style playing is kept (reblend refuses).
    const auto before = engine.getStyleTokens();
    engine.setPromptWeights({});
    check(waitFor([&] { return engine.arePromptsSettled(); }));
    check(engine.getStyleTokens() == before, "nothing active: kept");

    // An audio prompt in slot 3 with the texts: a two-second chord, looped to
    // the full 10 s by both (MagentaEngine loops it before the runner).
    if (engine.getCapabilities().audioPrompts)
    {
        auto clip = std::vector<float>((size_t) 2 * audioPromptSampleRate);

        for (size_t i = 0; i < clip.size(); ++i)
        {
            const auto t = (double) i / audioPromptSampleRate;
            clip[i] = (float) (0.2 * std::sin(2 * M_PI * 220 * t) + 0.15 * std::sin(2 * M_PI * 277.2 * t)
                               + 0.1 * std::sin(2 * M_PI * 329.6 * t));
        }

        auto looped = std::vector<float>((size_t) audioPromptMaxSamples);

        for (size_t i = 0; i < looped.size(); ++i)
            looped[i] = clip[i % clip.size()];

        engine.setAudioPrompt(3, "chord", clip.data(), (int) clip.size());
        prompts = engine.getPrompts();
        prompts[0].weight = 0.5f;
        prompts[1].weight = 0.f;
        prompts[2].weight = 0.f;
        prompts[3].weight = 0.5f;
        engine.setPrompts(prompts);

        reference.engine.set_audio_prompt_samples(3, "chord", looped.data(), looped.size());
        reference.engine.set_text_prompts({texts[0], texts[1], texts[2], "chord", "", ""},
                                          {0.5f, 0.f, 0.f, 0.5f, 0.f, 0.f});
        reference.waitSettled();
        compare("text 0.5 + audio prompt 0.5");
        check(engine.getPromptState(3) == PromptState::Ready, "the audio slot encoded");
    }
    else
        std::printf("    audio prompt skipped: no audio tower in the assets\n");

    engine.unload();
#else
    std::printf("    skipped: magentart is not in this build\n");
#endif
};

// A prompt reads Ready only once its style is the one playing. The slot used
// to turn Ready when its embedding came in, while the blend was still being
// quantised: a caller that waited for Ready and started then (MagnetaRender,
// the player's autoplay) primed its first frames on the old style, or none,
// and a greedy run then differed from Magenta's for good.
auto tReadyMeansStyle = test("EDSL/Engine/Prompts/readyMeansStyle") = []
{
    if (!hasDevice() || !haveMusicCoCa() || !std::filesystem::exists(findEdslWeights({}))
        || !std::filesystem::exists(getDefaultReplayCodesPath()))
    {
        std::printf("    skipped: needs a GPU, the MusicCoCa assets and the EDSL weights\n");
        return;
    }

    auto engine = EDSLEngine {makeOwned<ReplayTokenSource>(getDefaultReplayCodesPath())};
    auto loadResult = engine.load(getDefaultModelPaths());
    check(loadResult.ok, loadResult.error);
    check(engine.canEncodePrompts(), engine.getPromptEncoderError());

    if (!loadResult.ok || !engine.canEncodePrompts())
        return;

    // New texts every time, so each one is encoded and then quantised.
    const char* texts[] = {"heavy metal guitar",
                           "ambient piano",
                           "funky drums and bass",
                           "slow blues harmonica",
                           "chiptune arpeggios",
                           "orchestral strings swelling",
                           "reggae organ skank",
                           "lo-fi hip hop beat"};

    auto early = 0;

    for (const auto* text: texts)
    {
        engine.setPrompt(text);

        // Polled as tightly as a caller could: the first moment it is not
        // Encoding.
        auto state = PromptState::Encoding;
        const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(30);

        while ((state = engine.getPromptState()) == PromptState::Encoding
               && std::chrono::steady_clock::now() < giveUp)
            std::this_thread::yield();

        check(state == PromptState::Ready, std::string {"\""} + text + "\" is ready");
        const auto atReady = engine.getStyleTokens();

        check(waitFor([&] { return engine.arePromptsSettled(); }), "the prompts settle");
        const auto settled = engine.getStyleTokens();

        if (atReady != settled)
        {
            ++early;
            std::printf("    \"%s\": Ready before its style (%s, then %s)\n",
                        text,
                        atReady ? describe(*atReady).c_str() : "none",
                        settled ? describe(*settled).c_str() : "none");
        }
    }

    check(early == 0, "Ready only once the style is in");
    engine.unload();
};

// ---- Engine context --------------------------------------------------------

// Snapshots: saved, the reset target restarts the same audio every time, a
// second engine that loads the snapshot plays it too (the codec's state
// rebuilt from the history), running or stopped; factory resets agree across
// engines; garbage is refused.
auto tContextRoundTrip = test("EDSL/Engine/Context/roundTrip") = []
{
    if (!haveEngineWeights())
    {
        std::printf("    skipped: needs a GPU and the EDSL weights\n");
        return;
    }

    auto sampling = Sampling {};
    sampling.temperature = 1.1f;

    auto make = [&]
    {
        auto engine = makeOwned<EDSLEngine>();
        engine->setPrompt("musiccoca:679,132,480,389,160,1010,254,533,156,85,874,981");
        engine->setSampling(sampling);
        auto result = engine->load({});
        check(result.ok, result.error);
        return engine;
    };

    constexpr auto length = 10 * frameSamples;

    auto first = make();
    first->start();
    renderSamples(*first, 25 * frameSamples);
    first->stop();

    const auto start = std::chrono::steady_clock::now();
    const auto snapshot = first->saveContext();
    std::printf("    save: %.1f ms, %zu bytes\n",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(),
                snapshot ? snapshot->size() : 0);
    check(snapshot.has_value(), "saved");

    if (!snapshot)
        return;

    first->start();
    const auto a = renderSamples(*first, length);
    first->stop();
    first->start();
    const auto b = renderSamples(*first, length);
    first->stop();
    check(maxDifference(a, b) == 0.0, "the saved context is the reset target");

    auto second = make();
    check(!second->loadContext({1, 2, 3}).ok, "garbage is refused");
    auto loaded = second->loadContext(*snapshot);
    check(loaded.ok, loaded.error);
    second->start();
    const auto c = renderSamples(*second, length);
    std::printf("    another engine from the snapshot: max diff %.3e\n", maxDifference(a, c));
    check(maxDifference(a, c) == 0.0, "another engine plays the snapshot alike");

    // Loading while running continues from it at once.
    renderSamples(*second, 7 * frameSamples);
    check(second->loadContext(*snapshot).ok);
    const auto d = renderSamples(*second, length);
    check(maxDifference(a, d) == 0.0, "a running engine continues from a loaded context");
    second->stop();

    // Back to the factory state: two engines agree from there.
    first->resetToFactory();
    second->resetToFactory();
    first->start();
    second->start();
    const auto e = renderSamples(*first, length);
    const auto f = renderSamples(*second, length);
    check(maxDifference(e, f) == 0.0, "factory resets agree");
    check(maxDifference(a, e) > 0.0, "and differ from the snapshot");
    first->stop();
    second->stop();
};

// Silent prefill: the target afterwards, restarted twice, plays the same; the
// prefill takes about as long as its frames' temporal passes; a seed rotation
// changes the take, and the same rotation repeats it.
auto tSilentPrefill = test("EDSL/Engine/Context/silentPrefill") = []
{
    if (!haveEngineWeights())
    {
        std::printf("    skipped: needs a GPU and the EDSL weights\n");
        return;
    }

    auto engine = EDSLEngine {};
    engine.setPrompt("musiccoca:679,132,480,389,160,1010,254,533,156,85,874,981");
    auto result = engine.load({});
    check(result.ok, result.error);

    if (!result.ok)
        return;

    const auto start = std::chrono::steady_clock::now();
    auto prefill = engine.prefillSilence();
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(prefill.ok, prefill.error);
    std::printf("    prefillSilence(%d): %.0f ms\n", defaultSilentPrefillFrames, ms);
    check(!engine.isRunning(), "a stopped engine stays stopped");

    // Long enough for the music to come in out of the silence (the first
    // frames after it are near-certain silence, whatever the noise).
    constexpr auto length = 75 * frameSamples;
    engine.start();
    const auto a = renderSamples(engine, length);
    engine.stop();
    engine.start();
    const auto b = renderSamples(engine, length);
    engine.stop();
    check(maxDifference(a, b) == 0.0, "the prefilled state is the reset target");

    auto peak = 0.0;

    for (auto sample: a)
        peak = std::max(peak, (double) std::abs(sample));

    // 22 s of silent context can keep the model silent for a while; that
    // the prefill itself is magentart's is EDSL/Engine/Prefill/matchesMagentart.
    std::printf("    peak over the 3 s after the prefill: %.3f\n", peak);

    // While running: it carries on from the prefill.
    engine.start();
    renderSamples(engine, 5 * frameSamples);
    check(engine.prefillSilence(100).ok);
    check(engine.isRunning());
    renderSamples(engine, 4 * frameSamples);
    engine.stop();

    // Seed rotation, from the factory state (where there is music at once):
    // another take, and the same rotation repeats it.
    engine.resetToFactory();
    constexpr auto take = 25 * frameSamples;
    engine.start();
    const auto plain = renderSamples(engine, take);
    engine.stop();

    auto generation = Generation {};
    generation.seedRotation = 7;
    engine.setGeneration(generation);
    engine.start();
    const auto c = renderSamples(engine, take);
    engine.stop();
    engine.start();
    const auto d = renderSamples(engine, take);
    engine.stop();
    check(maxDifference(plain, c) > 0.0, "a seed rotation is another take");
    check(maxDifference(c, d) == 0.0, "the same rotation repeats it");
};

// Audio prefill through the engine: available once the encoder's weights are
// there, too-short clips refused, the prefilled state the reset target
// (restarted twice, it plays the same), a stopped engine left stopped and a
// running one carrying on. That the prefill is magentart's is
// EDSL/Engine/Prefill/audioMatchesMagentart.
auto tAudioPrefill = test("EDSL/Engine/Context/audioPrefill") = []
{
    const auto clipPath = (std::filesystem::path {getEdslDirectory()} / "reference"
                           / "encoder_reference.safetensors")
                              .string();

    if (!haveEngineWeights() || !std::filesystem::exists(getEdslEncoderWeightsPath())
        || !std::filesystem::exists(clipPath))
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and encoder and %s\n",
                    clipPath.c_str());
        return;
    }

    auto clipFile = SafeTensorsFile {clipPath};
    auto clip = clipFile.data<float>("audio");
    const auto clipFrames = (int) (clip.size() / 2);

    auto engine = EDSLEngine {};
    engine.setPrompt("musiccoca:679,132,480,389,160,1010,254,533,156,85,874,981");
    auto result = engine.load({});
    check(result.ok, result.error);

    if (!result.ok)
        return;

    check(engine.getCapabilities().audioPrefill, "audio prefill is available");
    check(!engine.prefillAudio(clip.data(), 2 * engineSampleRate).ok, "2 s is too short");

    const auto start = std::chrono::steady_clock::now();
    auto prefill = engine.prefillAudio(clip.data(), clipFrames);
    const auto ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    check(prefill.ok, prefill.error);
    std::printf("    prefillAudio(%.1f s): %.0f ms\n", (double) clipFrames / engineSampleRate, ms);
    check(!engine.isRunning(), "a stopped engine stays stopped");

    constexpr auto length = 50 * frameSamples;
    engine.start();
    const auto a = renderSamples(engine, length);
    engine.stop();
    engine.start();
    const auto b = renderSamples(engine, length);
    engine.stop();
    check(maxDifference(a, b) == 0.0, "the prefilled state is the reset target");

    auto peak = 0.0;

    for (auto sample: a)
        peak = std::max(peak, (double) std::abs(sample));

    std::printf("    peak over the 2 s after the prefill: %.3f\n", peak);
    check(peak > 0.01, "it carries on with music");

    // While running: it carries on from the new prefill.
    engine.start();
    renderSamples(engine, 5 * frameSamples);
    check(engine.prefillAudio(clip.data(), clipFrames).ok);
    check(engine.isRunning());
    renderSamples(engine, 4 * frameSamples);
    engine.stop();
};

// reset() while running: the stream starts over from the reset target, with
// the fade in over the first frame.
auto tResetRestarts = test("EDSL/Engine/Context/resetRestarts") = []
{
    if (!haveEngineWeights())
    {
        std::printf("    skipped: needs a GPU and the EDSL weights\n");
        return;
    }

    auto engine = EDSLEngine {};
    engine.setPrompt("musiccoca:679,132,480,389,160,1010,254,533,156,85,874,981");
    auto result = engine.load({});
    check(result.ok, result.error);

    if (!result.ok)
        return;

    constexpr auto length = 8 * frameSamples;
    engine.start();
    const auto a = renderSamples(engine, length);
    renderSamples(engine, 5 * frameSamples);
    engine.reset();
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    const auto b = renderSamples(engine, length);
    engine.stop();

    // Past the fade (two frames), the same audio but for the envelope's tail
    // (it approaches 1 exponentially, as magentart's).
    auto worst = 0.0;
    auto peak = 0.0;

    for (size_t i = 4 * frameSamples; i < a.size(); ++i)
    {
        worst = std::max(worst, (double) std::abs(a[i] - b[i]));
        peak = std::max(peak, (double) std::abs(a[i]));
    }

    std::printf("    after reset, max diff past the fade %.3e (peak %.3f)\n", worst, peak);
    check(peak > 0.01 && worst < 1e-3 * peak, "reset restarts the stream");
};

// ---- Output stage ----------------------------------------------------------

// Volume, mute, the MIDI gate and the buffer size, on the replay source (the
// same audio every start).
auto tOutputStage = test("EDSL/Engine/Output/volumeMuteGateBuffer") = []
{
    if (!hasDevice() || !std::filesystem::exists(findEdslWeights({}))
        || !std::filesystem::exists(getDefaultReplayCodesPath()))
    {
        std::printf("    skipped: needs a GPU, the EDSL weights and the replay codes\n");
        return;
    }

    auto engine = EDSLEngine {makeOwned<ReplayTokenSource>(getDefaultReplayCodesPath())};
    auto result = engine.load({});
    check(result.ok, result.error);

    if (!result.ok)
        return;

    constexpr auto length = 10 * frameSamples;
    constexpr auto settled = (size_t) 2 * 4800; // interleaved: 100 ms

    auto take = [&](const Playback& playback)
    {
        engine.setPlayback(playback);
        engine.start();
        auto audio = renderSamples(engine, length);
        engine.stop();
        return audio;
    };

    const auto unity = take({});
    auto quiet = Playback {};
    quiet.volumeDecibels = -6.f;
    const auto lower = take(quiet);

    const auto expected = std::pow(10.f, -6.f / 20.f);
    auto worst = 0.0;
    auto peak = 0.0;

    for (auto i = settled; i < unity.size(); ++i)
    {
        worst = std::max(worst, (double) std::abs(lower[i] - expected * unity[i]));
        peak = std::max(peak, (double) std::abs(unity[i]));
    }

    std::printf("    -6 dB: max deviation %.3e (peak %.3f)\n", worst, peak);
    check(peak > 0.01, "there is audio");
    check(worst < 1e-3 * peak, "volume applies");

    auto mute = Playback {};
    mute.mute = true;
    const auto muted = take(mute);
    auto mutedPeak = 0.0;

    for (auto i = settled; i < muted.size(); ++i)
        mutedPeak = std::max(mutedPeak, (double) std::abs(muted[i]));

    check(mutedPeak < 1e-3 * peak, "mute silences");

    // The gate: nothing held, nothing heard; a held note opens it.
    take({}); // the gain back to unity
    auto gate = Playback {};
    gate.midiGate = true;
    const auto closed = take(gate);
    auto closedPeak = 0.0;

    for (auto sample: closed)
        closedPeak = std::max(closedPeak, (double) std::abs(sample));

    check(closedPeak == 0.0, "the gate is closed with no note held");

    engine.noteOn(60);
    const auto open = take(gate);
    worst = 0.0;

    for (auto i = settled; i < open.size(); ++i)
        worst = std::max(worst, (double) std::abs(open[i] - unity[i]));

    check(worst < 1e-3 * peak, "a held note opens it");
    engine.allNotesOff();

    // The buffer size applies at start.
    for (auto size: bufferSizeChoices)
    {
        auto playback = Playback {};
        playback.bufferSamples = size;
        engine.setPlayback(playback);
        engine.start();
        check(engine.getMetrics().bufferCapacity == size, "the ring is the size asked for");
        const auto primed = engine.getMetrics().bufferedSamples;
        const auto expected = std::min(3, size / frameSamples) * frameSamples;
        check(size <= 4096 ? primed == expected : primed >= expected,
              "as many primed frames as fit, as magentart's ring");
        engine.stop();
    }

    engine.unload();
};
