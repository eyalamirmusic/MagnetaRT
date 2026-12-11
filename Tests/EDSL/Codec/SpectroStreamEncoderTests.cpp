#include "CodecTestSupport.h"

#include <MagnetaRT/EDSL/Codec/SpectroStreamEncoder.h>
#include <MagnetaRT/EDSL/Engine/EDSLEngine.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <chrono>
#include <filesystem>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

// The SpectroStream encoder against Tools/Reference/make_encoder_reference.py:
// a 12 s clip of the model's own music, the layer graph's per-stage outputs
// for its first frames, and its embeddings and codes (the Python spec, which
// sequence_layers' layer() and the shipped spectrostream_encoder.mlxfn agree
// with code for code on this clip).

namespace
{
std::string edslDataPath(const std::string& relative)
{
    return (std::filesystem::path {getMagentaHome()} / "edsl" / relative).string();
}

struct EncoderFiles
{
    std::string weights = edslDataPath("spectrostream_encoder.safetensors");
    std::string reference = edslDataPath("reference/encoder_reference.safetensors");

    bool present() const
    {
        return std::filesystem::exists(weights) && std::filesystem::exists(reference);
    }
};

struct Difference
{
    double maxAbs = 0.0;
    double scale = 0.0;

    double relative() const { return scale > 0.0 ? maxAbs / scale : maxAbs; }
};

Difference compare(const Vector<float>& actual, std::span<const float> expected)
{
    auto d = Difference {};

    if ((std::size_t) actual.size() != expected.size())
    {
        d.maxAbs = 1e30;
        return d;
    }

    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        d.maxAbs = std::max(d.maxAbs, (double) std::abs(actual[(int) i] - expected[i]));
        d.scale = std::max(d.scale, (double) std::abs(expected[i]));
    }

    return d;
}

struct CodeMatch
{
    int frames = 0;
    int framesIdentical = 0;
    int codes = 0;
    int codesIdentical = 0;
    int firstLevelIdentical = 0;
};

CodeMatch matchCodes(const std::vector<std::int32_t>& actual,
                     std::span<const std::int32_t> expected,
                     int frames)
{
    constexpr auto levels = SpectroStreamEncoder::levelCount;
    auto m = CodeMatch {};
    m.frames = frames;
    m.codes = frames * levels;

    for (auto f = 0; f < frames; ++f)
    {
        auto same = true;

        for (auto l = 0; l < levels; ++l)
        {
            auto i = (std::size_t) (f * levels + l);
            auto equal = actual[i] == expected[i];
            m.codesIdentical += equal ? 1 : 0;
            m.firstLevelIdentical += (l == 0 && equal) ? 1 : 0;
            same = same && equal;
        }

        m.framesIdentical += same ? 1 : 0;

        if (!same && f + 1 - m.framesIdentical <= 3)
        {
            auto level = 0;

            while (actual[(size_t) (f * levels + level)] == expected[(size_t) (f * levels + level)])
                ++level;

            std::printf("      frame %d differs from level %d on\n", f, level);
        }
    }

    return m;
}

void print(const char* label, const CodeMatch& m)
{
    std::printf("    %s: %d of %d frames identical, %d of %d codes, level 0 %d of %d\n",
                label,
                m.framesIdentical,
                m.frames,
                m.codesIdentical,
                m.codes,
                m.firstLevelIdentical,
                m.frames);
}

struct TapCheck
{
    SpectroStreamEncoder::Tap tap;
    const char* reference;
};

using Tap = SpectroStreamEncoder::Tap;

const TapCheck tapChecks[] = {
    {Tap::Stft, "tap.stft"},
    {Tap::BaseConv, "tap.base_conv"},
    {Tap::Encoder0, "tap.encoder_0"},
    {Tap::Encoder1, "tap.encoder_1"},
    {Tap::Encoder2, "tap.encoder_2"},
    {Tap::Encoder3, "tap.encoder_3"},
    {Tap::Encoder4, "tap.encoder_4"},
    {Tap::Encoder5, "tap.encoder_5"},
    {Tap::Encoder6, "tap.encoder_6"},
    {Tap::Bottleneck, "tap.bottleneck"},
};
} // namespace

// Every stage over the reference's first tap_frames STFT frames: one chunk
// that long, so each tap is exactly the chunk's frames. The audio past them
// is passed too, as the last frame's lookahead.
auto tEncoderTaps = test("EDSL/Codec/SpectroStreamEncoder/tapsMatchReference") = []
{
    auto files = EncoderFiles {};

    if (!hasDevice() || !files.present())
    {
        std::printf("    skipped: needs a GPU and %s, %s\n",
                    files.weights.c_str(),
                    files.reference.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    check(weights.isValid(), weights.error());
    check(reference.isValid(), reference.error());

    const auto tapFrames = (int) reference.tensor("tap.stft").shape[1];
    auto encoder = SpectroStreamEncoder {weights, tapFrames / 4};
    check(weights.copiedTensorCount() == 0, "the encoder weights are bound in place");

    auto audio = reference.data<float>("audio");
    encoder.encode(audio, tapFrames / 4);

    for (const auto& c: tapChecks)
    {
        auto d = compare(encoder.read(c.tap), reference.data<float>(c.reference));
        std::printf("    %-16s max abs %.3e  scale %.3e  rel %.3e\n",
                    c.reference,
                    d.maxAbs,
                    d.scale,
                    d.relative());
        // f32 noise, growing through the ELUs: Python's own spec and
        // sequence_layers' layer() differ by as much (2e-3 on the embeddings).
        check(d.relative() < 1e-3, c.reference);
    }
};

// The whole clip: embeddings close, codes identical for nearly every frame.
// RVQ is an argmin over distances that a last-bit difference in the
// embedding can tip where two codebook rows are almost equally near, and a
// level that tips changes every residual after it, so this is the documented
// tolerance: at least 98% of frames identical in all 12 levels and 99.5% of
// level-0 codes; on Apple GPUs it has been every one.
auto tEncoderCodes = test("EDSL/Codec/SpectroStreamEncoder/codesMatchReference") = []
{
    auto files = EncoderFiles {};

    if (!hasDevice() || !files.present())
    {
        std::printf("    skipped: needs a GPU and the encoder files\n");
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto audio = reference.data<float>("audio");
    auto expected = reference.data<std::int32_t>("codes");
    const auto frames = (int) reference.tensor("codes").shape[0];

    auto encoder = SpectroStreamEncoder {weights};
    auto codes = encoder.encode(audio);
    check((int) codes.size() == frames * SpectroStreamEncoder::levelCount);

    auto embedding = compare(encoder.readEmbeddings(), reference.data<float>("embedding"));
    std::printf("    embeddings: max abs %.3e  scale %.3e  rel %.3e\n",
                embedding.maxAbs,
                embedding.scale,
                embedding.relative());
    check(embedding.relative() < 1e-4, "embeddings");

    auto m = matchCodes(codes, expected, frames);
    print("codes vs Python", m);
    check(m.framesIdentical * 100 >= frames * 98, "frames identical");
    check(m.firstLevelIdentical * 1000 >= frames * 995, "level-0 codes identical");

    if (reference.contains("codes_mlxfn"))
    {
        auto shipped = matchCodes(codes, reference.data<std::int32_t>("codes_mlxfn"), frames);
        print("codes vs spectrostream_encoder.mlxfn", shipped);
        check(shipped.framesIdentical * 100 >= frames * 98, "frames identical to the graph's");
    }

    // A different chunking is the same computation (up to split-K's order).
    auto small = SpectroStreamEncoder {weights, 7};
    auto chunked = matchCodes(small.encode(audio), codes, frames);
    print("chunks of 7 vs 25", chunked);
    check(chunked.framesIdentical * 100 >= frames * 98, "chunking does not change the codes");
};

// Silence encodes to the codes EDSLEngine has built in (magentart's
// prefill_silence, from the graph's middle frame) once the convolutions'
// zero history has scrolled out. The graph gets them from frame 1 on; here
// frame 2 has been seen to differ at level 3 (913 for 457: a near tie while
// the state still settles), so only frames 3 on are required to match.
auto tEncoderSilence = test("EDSL/Codec/SpectroStreamEncoder/silence") = []
{
    auto files = EncoderFiles {};

    if (!hasDevice() || !std::filesystem::exists(files.weights))
    {
        std::printf("    skipped: needs a GPU and %s\n", files.weights.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto encoder = SpectroStreamEncoder {weights};
    auto silence = std::vector<float>((size_t) 60 * 1920 * 2, 0.f);
    auto codes = encoder.encode(silence);

    auto matching = 0;

    for (auto f = 1; f < 60; ++f)
    {
        auto same = std::equal(silentCodes.begin(), silentCodes.end(), codes.begin() + f * 12);
        matching += same ? 1 : 0;

        if (!same)
        {
            std::printf("    frame %d:", f);

            for (auto l = 0; l < 12; ++l)
                std::printf(" %d", codes[(size_t) (f * 12 + l)]);

            std::printf("\n");
        }
    }

    std::printf("    %d of 59 frames from frame 1 on are the silent codes\n", matching);

    for (auto f = 3; f < 60; ++f)
        check(std::equal(silentCodes.begin(), silentCodes.end(), codes.begin() + f * 12),
              "frame " + std::to_string(f));
};

// What audio prefill costs: the full 28 s magentart encodes (the clip looped).
auto tEncoderTiming = test("EDSL/Codec/SpectroStreamEncoder/timing") = []
{
    auto files = EncoderFiles {};

    if (!hasDevice() || !files.present())
    {
        std::printf("    skipped: needs a GPU and the encoder files\n");
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto clip = reference.data<float>("audio");

    constexpr auto frames = 700;
    auto audio = std::vector<float>((size_t) frames * 1920 * 2);

    for (std::size_t i = 0; i < audio.size(); ++i)
        audio[i] = clip[i % clip.size()];

    auto start = std::chrono::steady_clock::now();
    auto encoder = SpectroStreamEncoder {weights};
    auto built = std::chrono::steady_clock::now();

    auto best = 1e30;

    for (auto run = 0; run < 3; ++run)
    {
        auto t0 = std::chrono::steady_clock::now();
        auto codes = encoder.encode(audio);
        auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best = std::min(best, ms);
        check((int) codes.size() == frames * 12);
    }

    std::printf("    construct %.0f ms; encode 28 s: %.0f ms (best of 3), GPU %.1f ms\n",
                std::chrono::duration<double, std::milli>(built - start).count(),
                best,
                encoder.lastTimings().milliseconds);
};
