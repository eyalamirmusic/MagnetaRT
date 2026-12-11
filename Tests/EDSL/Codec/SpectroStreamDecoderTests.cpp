#include "CodecTestSupport.h"

#include <MagnetaRT/EDSL/Engine/EDSLEngine.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <chrono>
#include <filesystem>
#include <thread>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
using Tap = SpectroStreamDecoder::Tap;

// Tools/Reference's outputs, under $MAGENTA_HOME/magenta-rt-v3/edsl.
std::string edslDataPath(const std::string& relative)
{
    return (std::filesystem::path {getMagentaHome()} / "edsl" / relative).string();
}

struct DecoderFiles
{
    std::string weights = edslDataPath("mrt2_small_weights.safetensors");
    std::string reference = edslDataPath("reference/codec_reference.safetensors");

    bool present() const
    {
        return std::filesystem::exists(weights) && std::filesystem::exists(reference);
    }
};

struct Difference
{
    double maxAbs = 0.0;
    double scale = 0.0; // the reference's largest magnitude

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

// One frame's slice of a reference tensor whose first axis is the frame.
std::span<const float> frameOf(const SafeTensorsFile& file, const std::string& name, int frame)
{
    auto all = file.data<float>(name);
    auto frames = file.tensor(name).shape[0];
    auto per = all.size() / (std::size_t) frames;
    return all.subspan((std::size_t) frame * per, per);
}

struct TapCheck
{
    Tap tap;
    const char* reference;
};

const TapCheck tapChecks[] = {
    {Tap::Input, "codec.input.out"},
    {Tap::InputUnit, "codec.input_unit.out"},
    {Tap::Decoder0, "codec.decoder_0.out"},
    {Tap::Decoder1, "codec.decoder_1.out_batched"},
    {Tap::Decoder2, "codec.decoder_2.out_batched"},
    {Tap::Decoder3, "codec.decoder_3.out_batched"},
    {Tap::Decoder4, "codec.decoder_4.out_batched"},
    {Tap::Decoder5, "codec.decoder_5.out_batched"},
    {Tap::Decoder6, "codec.decoder_6.out_batched"},
    {Tap::Output, "codec.grouped.out"},
};
} // namespace

// The whole streaming decoder against sequence_layers' own run of it
// (Tools/Reference/make_reference.py, bit-exact with the shipped .mlxfn): 50
// frames of real codes from a fresh state, every intermediate of the first 6
// frames, and the audio of all 50, f32 and int16.
auto tDecoderMatchesReference = test("EDSL/Codec/SpectroStreamDecoder/matchesReference") = []
{
    auto files = DecoderFiles {};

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

    auto decoder = SpectroStreamDecoder {weights};

    // export_weights.py aligns every tensor, so the decoder binds the mapped
    // file in place and nothing is copied.
    auto misaligned = 0;

    for (const auto& [name, info]: weights.tensors())
        misaligned += weights.isZeroCopy(name) ? 0 : 1;

    std::printf("    weights: %d of %d tensors not zero-copy, %d copied by the decoder\n",
                misaligned,
                (int) weights.tensors().size(),
                weights.copiedTensorCount());
    check(weights.copiedTensorCount() == 0, "the codec weights are bound in place");

    auto codes = reference.data<std::int32_t>("codec.codes");
    auto frames = (int) reference.tensor("codec.codes").shape[0];
    auto captured = (int) reference.tensor("codec.input.out").shape[0];
    auto expectedAudio = reference.data<float>("codec.audio_f32");
    auto expectedPcm = reference.data<std::int16_t>("codec.audio_int16");

    constexpr auto perFrame = SpectroStreamDecoder::samplesPerFrame
                              * SpectroStreamDecoder::audioChannels;

    auto worstRvq = Difference {};
    Difference worstTap[std::size(tapChecks)];
    auto audioDifference = Difference {};
    auto worstRelativeAudio = 0.0;
    auto pcmDiffering = 0;
    auto pcmWorst = 0;
    auto audio = sized(perFrame);
    auto pcm = Vector<std::int16_t>();
    pcm.resize(perFrame);

    for (auto f = 0; f < frames; ++f)
    {
        decoder.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));

        auto rvq = compare(decoder.read(Tap::Rvq), frameOf(reference, "codec.rvq_embedding", f));
        worstRvq.maxAbs = std::max(worstRvq.maxAbs, rvq.maxAbs);
        worstRvq.scale = std::max(worstRvq.scale, rvq.scale);

        if (f < captured)
        {
            for (std::size_t i = 0; i < std::size(tapChecks); ++i)
            {
                auto d = compare(decoder.read(tapChecks[i].tap),
                                 frameOf(reference, tapChecks[i].reference, f));

                if (d.relative() > 1e-4)
                    std::printf("    frame %d %s: max abs %.3e (scale %.3e)\n",
                                f,
                                tapChecks[i].reference,
                                d.maxAbs,
                                d.scale);

                worstTap[i].maxAbs = std::max(worstTap[i].maxAbs, d.maxAbs);
                worstTap[i].scale = std::max(worstTap[i].scale, d.scale);
            }
        }

        auto expected = expectedAudio.subspan((std::size_t) f * perFrame, perFrame);
        auto d = compare(audio, expected);
        audioDifference.maxAbs = std::max(audioDifference.maxAbs, d.maxAbs);
        audioDifference.scale = std::max(audioDifference.scale, d.scale);

        for (auto i = 0; i < perFrame; ++i)
            worstRelativeAudio = std::max(worstRelativeAudio,
                                          std::abs(audio[i] - expected[(std::size_t) i])
                                              / std::max(1e-3, (double) std::abs(expected[(std::size_t) i])));

        SpectroStreamDecoder::toInt16(spanOf(audio), spanOf(pcm));

        for (auto i = 0; i < perFrame; ++i)
        {
            auto delta = std::abs((int) pcm[i] - (int) expectedPcm[(std::size_t) (f * perFrame + i)]);
            pcmDiffering += delta != 0 ? 1 : 0;
            pcmWorst = std::max(pcmWorst, delta);
        }
    }

    std::printf("    rvq embedding: max abs %.3e (scale %.3e)\n", worstRvq.maxAbs, worstRvq.scale);

    for (std::size_t i = 0; i < std::size(tapChecks); ++i)
        std::printf("    %-30s max abs %.3e  scale %.3e  rel %.3e\n",
                    tapChecks[i].reference,
                    worstTap[i].maxAbs,
                    worstTap[i].scale,
                    worstTap[i].relative());

    std::printf("    audio f32 (%d frames): max abs %.3e (peak %.3e), max rel (|x|>=1e-3) %.3e\n",
                frames,
                audioDifference.maxAbs,
                audioDifference.scale,
                worstRelativeAudio);
    std::printf("    audio int16: %d of %d samples differ, worst by %d LSB\n",
                pcmDiffering,
                frames * perFrame,
                pcmWorst);

    check(worstRvq.maxAbs == 0.0, "rvq embedding is bit-exact");

    for (std::size_t i = 0; i < std::size(tapChecks); ++i)
        check(worstTap[i].relative() < 1e-4, tapChecks[i].reference);

    check(audioDifference.maxAbs < 1e-4, "audio f32");
    check(pcmWorst <= 1, "int16 within one LSB");
};

// The greedy LM reference (the shipped graph's tokens and its int16 audio for
// 20 frames, Tools/Reference): decoding the graph's tokens gives the graph's
// int16 with no frame of offset, through toInt16 and through the fused stage.
auto tDecoderGreedyAlignment = test("EDSL/Codec/SpectroStreamDecoder/matchesGraphInt16") = []
{
    auto files = DecoderFiles {};
    const auto greedyPath = edslDataPath("reference/lm_greedy_q8.safetensors");

    if (!hasDevice() || !files.present() || !std::filesystem::exists(greedyPath))
        return;

    auto weights = SafeTensorsFile {files.weights};
    auto greedy = SafeTensorsFile {greedyPath};
    auto decoder = SpectroStreamDecoder {weights};
    auto codes = greedy.data<std::int32_t>("tokens.codes_all");
    auto pcm = greedy.data<std::int16_t>("audio_int16");
    const auto frames = (int) greedy.tensor("tokens.codes_all").shape[0];
    constexpr auto perFrame = 3840;

    auto decoded = Vector<std::int16_t>();
    auto audio = sized(perFrame);
    auto frame = Vector<std::int16_t>();
    frame.resize(perFrame);

    for (auto f = 0; f < frames; ++f)
    {
        decoder.decode(codes.subspan((size_t) f * 12, 12), spanOf(audio));
        SpectroStreamDecoder::toInt16(spanOf(audio), spanOf(frame));

        for (auto i = 0; i < perFrame; ++i)
            decoded.push_back(frame[i]);
    }

    // Frame k of the graph is frame k of the decoder: no extra latency.
    auto worstCpu = 0;
    auto differingCpu = 0;

    for (size_t i = 0; i < (size_t) frames * perFrame; ++i)
    {
        auto d = std::abs((int) pcm[i] - (int) decoded[(int) i]);
        worstCpu = std::max(worstCpu, d);
        differingCpu += d != 0 ? 1 : 0;
    }

    // The fused int16 output stage: every sample should be the graph's int16
    // exactly (as int16 / 32768).
    decoder.reset();
    decoder.setOutputStage(0.f, true);

    auto worstFused = 0;
    auto differingFused = 0;

    for (auto f = 0; f < frames; ++f)
    {
        decoder.decode(codes.subspan((size_t) f * 12, 12), spanOf(audio));

        for (auto i = 0; i < perFrame; ++i)
        {
            auto value = (double) audio[i] * 32768.0;
            auto d = (int) std::abs(value - (double) pcm[(size_t) (f * perFrame + i)]);
            check(value == std::floor(value), "the fused output is whole int16 steps");
            worstFused = std::max(worstFused, d);
            differingFused += d != 0 ? 1 : 0;
        }
    }

    std::printf("    greedy graph int16 vs decoder, %d frames aligned at offset 0:\n"
                "      toInt16 on the CPU: %d of %d samples differ, worst %d LSB\n"
                "      fused int16 stage:  %d differ, worst %d LSB\n",
                frames,
                differingCpu,
                frames * perFrame,
                worstCpu,
                differingFused,
                worstFused);
    check(worstCpu <= 1 && worstFused <= 1);
};

// Streaming state really is reset: the same codes after reset() give the same
// audio as from a fresh decoder, and the first frame is the lookahead's
// silence.
auto tDecoderReset = test("EDSL/Codec/SpectroStreamDecoder/resetRestarts") = []
{
    auto files = DecoderFiles {};

    if (!hasDevice() || !files.present())
        return;

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto decoder = SpectroStreamDecoder {weights};
    auto codes = reference.data<std::int32_t>("codec.codes");

    constexpr auto perFrame = SpectroStreamDecoder::samplesPerFrame
                              * SpectroStreamDecoder::audioChannels;

    auto run = [&]
    {
        auto all = Vector<float>();
        auto audio = sized(perFrame);

        for (auto f = 0; f < 4; ++f)
        {
            decoder.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));

            for (auto i = 0; i < perFrame; ++i)
                all.push_back(audio[i]);
        }

        return all;
    };

    auto first = run();
    decoder.reset();
    auto second = run();

    check(exactlyEqual(first, second), "same audio after reset");

    auto silent = true;

    for (auto i = 0; i < perFrame; ++i)
        silent = silent && first[i] == 0.f;

    check(silent, "the first frame is silent");
};

// The codec's streaming state reaches back a fixed number of frames (every
// layer is a finite convolution in time), so a fresh decoder fed the last
// EDSLEngine::codecHistoryFrames frames of codes is in exactly the state a
// decoder that played the whole stream is: what the engine's context
// snapshots rely on. Also prints how far back the state actually reaches.
auto tDecoderHistoryRestores = test("EDSL/Codec/SpectroStreamDecoder/historyRestoresState") = []
{
    auto files = DecoderFiles {};

    if (!hasDevice() || !files.present())
    {
        std::printf("    skipped: needs a GPU and %s\n", files.reference.c_str());
        return;
    }

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto codes = reference.data<std::int32_t>("codec.codes");
    const auto frames = (int) (codes.size() / 12);

    constexpr auto perFrame = SpectroStreamDecoder::samplesPerFrame
                              * SpectroStreamDecoder::audioChannels;
    constexpr auto history = EDSLEngine::codecHistoryFrames;
    constexpr auto checked = 6;
    const auto restartAt = std::min(frames - checked, history + 14);

    check(frames >= restartAt + checked, "enough reference frames");

    auto continuous = SpectroStreamDecoder {weights};
    auto played = std::vector<Vector<float>> {};

    for (auto f = 0; f < restartAt + checked; ++f)
    {
        auto audio = sized(perFrame);
        continuous.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));
        played.push_back(audio);
    }

    auto restored = SpectroStreamDecoder {weights};

    auto matchesWith = [&](int warmFrames)
    {
        restored.reset();
        auto scratch = sized(perFrame);

        for (auto f = restartAt - warmFrames; f < restartAt; ++f)
            restored.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(scratch));

        auto same = true;

        for (auto f = restartAt; f < restartAt + checked; ++f)
        {
            auto audio = sized(perFrame);
            restored.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));
            same = same && exactlyEqual(audio, played[(size_t) f]);
        }

        return same;
    };

    auto reach = -1;

    for (auto warm = 1; warm <= history && reach < 0; ++warm)
        if (matchesWith(warm))
            reach = warm;

    std::printf("    the codec's state reaches back %d frames (snapshots keep %d)\n", reach, history);
    check(reach > 0 && reach <= history, "the history restores the state exactly");
    check(matchesWith(history), "with the full history too");
};

void timeDecoder(SpectroStreamDecoder& decoder, std::span<const std::int32_t> codes);

// End-to-end cost of one frame: the GPU's time for the command buffer, and the
// wall time of decode() including the codes upload, the commit, the wait and
// the read-back. Then the per-layer breakdown.
auto tDecoderTiming = test("EDSL/Codec/SpectroStreamDecoder/timing") = []
{
    auto files = DecoderFiles {};

    if (!hasDevice() || !files.present())
        return;

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto decoder = SpectroStreamDecoder {weights};
    auto codes = reference.data<std::int32_t>("codec.codes");

    for (auto splitK: {false, true})
    {
        std::printf("    split-K %s:\n", splitK ? "on" : "off");
        decoder.setSplitK(splitK);
        decoder.setPerLayerPasses(false);
        decoder.reset();
        timeDecoder(decoder, codes);
    }
};

// The same frames at the pace the engine makes them, one every 40 ms, which is
// what idles the GPU between frames: GPU time and wall time per frame,
// against the back-to-back numbers above. Optionally with a one-element
// dispatch every `keepAliveMicroseconds` in the gaps (EDSLEngine's
// gpuKeepAliveMicroseconds).
void timePaced(SpectroStreamDecoder& decoder,
               std::span<const std::int32_t> codes,
               int keepAliveMicroseconds)
{
    auto audio = sized(SpectroStreamDecoder::samplesPerFrame * SpectroStreamDecoder::audioChannels);
    auto& device = eacp::GPU::Device::shared();
    auto poke = CopyBlocks {};
    poke.prepare();
    auto in = storageOf(filledWith(4, 0.f));
    auto out = storageOf(filledWith(4, 0.f));

    constexpr auto frames = 50;
    auto gpu = Vector<double>();
    auto wall = Vector<double>();
    auto next = std::chrono::steady_clock::now();

    decoder.reset();

    for (auto f = 0; f < frames; ++f)
    {
        next += std::chrono::milliseconds(40);

        auto start = std::chrono::steady_clock::now();
        decoder.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));
        auto end = std::chrono::steady_clock::now();

        wall.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        gpu.push_back(decoder.lastTimings().milliseconds);

        while (std::chrono::steady_clock::now() < next)
        {
            if (keepAliveMicroseconds <= 0)
            {
                std::this_thread::sleep_until(next);
                break;
            }

            auto commands = device.makeCommandBuffer();

            {
                auto pass = commands.beginCompute();
                poke.input = in;
                poke.output = out;
                poke.dispatch(pass, 1, 1, 1, 1);
            }

            commands.commit();
            std::this_thread::sleep_for(std::chrono::microseconds(keepAliveMicroseconds));
        }
    }

    std::sort(gpu.begin(), gpu.end());
    std::sort(wall.begin(), wall.end());
    std::printf("    paced at 25 Hz, keep-alive %s: GPU median %.3f ms; wall median %.3f ms\n",
                keepAliveMicroseconds > 0
                    ? (std::to_string(keepAliveMicroseconds) + " us").c_str()
                    : "off",
                gpu[gpu.size() / 2],
                wall[wall.size() / 2]);
}

auto tDecoderPacedTiming = test("EDSL/Codec/SpectroStreamDecoder/pacedTiming") = []
{
    auto files = DecoderFiles {};

    if (!hasDevice() || !files.present())
        return;

    auto weights = SafeTensorsFile {files.weights};
    auto reference = SafeTensorsFile {files.reference};
    auto decoder = SpectroStreamDecoder {weights};
    auto codes = reference.data<std::int32_t>("codec.codes");

    for (auto keepAlive: {0, 200, 1000})
        timePaced(decoder, codes, keepAlive);
};

void timeDecoder(SpectroStreamDecoder& decoder, std::span<const std::int32_t> codes)
{
    auto audio = sized(SpectroStreamDecoder::samplesPerFrame * SpectroStreamDecoder::audioChannels);

    constexpr auto frames = 50;
    auto gpu = Vector<double>();
    auto wall = Vector<double>();

    for (auto f = 0; f < frames; ++f)
    {
        auto start = std::chrono::steady_clock::now();
        decoder.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));
        auto end = std::chrono::steady_clock::now();

        wall.push_back(std::chrono::duration<double, std::milli>(end - start).count());

        if (!decoder.lastTimings().passes.empty())
            gpu.push_back(decoder.lastTimings().milliseconds);
    }

    check(gpu.size() == frames, "every frame was timed");

    if (gpu.empty())
        return;

    auto median = [](Vector<double> values)
    {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2];
    };

    auto sortedWall = wall;
    std::sort(sortedWall.begin(), sortedWall.end());

    std::printf("    per frame over %d frames: GPU median %.3f ms; wall median %.3f ms, "
                "max %.3f ms (budget 40 ms)\n",
                frames,
                median(gpu),
                median(wall),
                sortedWall[sortedWall.size() - 1]);

    decoder.setPerLayerPasses(true);
    decoder.reset();

    auto sums = std::map<std::string, double>();
    auto order = Vector<std::string>();

    for (auto f = 0; f < 20; ++f)
    {
        decoder.decode(codes.subspan((std::size_t) f * 12, 12), spanOf(audio));

        if (f < 2)
            continue;

        for (const auto& pass: decoder.lastTimings().passes)
        {
            if (!sums.contains(pass.label))
                order.push_back(pass.label);

            sums[pass.label] += pass.milliseconds / 18.0;
        }
    }

    for (const auto& label: order)
        std::printf("      %-12s %.4f ms\n", label.c_str(), sums[label]);
}
