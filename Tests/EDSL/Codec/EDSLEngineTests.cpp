#include "CodecTestSupport.h"

#include <MagnetaRT/EDSL/Engine/EDSLEngine.h>
#include <MagnetaRT/EDSL/Engine/MusicCoCaEncoder.h>
#include <MagnetaRT/EDSL/Engine/ReplayTokenSource.h>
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
// The stub source explicitly: EDSLEngine() defaults to the Depthformer.
EDSLEngine makeReplayEngine()
{
    return EDSLEngine {makeOwned<ReplayTokenSource>(getDefaultReplayCodesPath())};
}
} // namespace

auto tStereoRing = test("EDSL/Engine/StereoRing/wrapsAndRefuses") = []
{
    auto ring = StereoRing {};
    ring.prepare(6);
    check(ring.capacity() == 8);

    float left[8], right[8], interleaved[10];

    for (auto i = 0; i < 5; ++i)
    {
        interleaved[2 * i] = (float) i;
        interleaved[2 * i + 1] = (float) -i;
    }

    check(ring.writeInterleaved(interleaved, 5));
    check(!ring.writeInterleaved(interleaved, 4), "a frame that does not fit is refused whole");
    check(ring.read(left, right, 3) == 3 && left[2] == 2.f && right[2] == -2.f);
    check(ring.writeInterleaved(interleaved, 5), "wraps around");
    check(ring.available() == 7);
    check(ring.read(left, right, 8) == 7);
    check(left[1] == 4.f && left[2] == 0.f && right[6] == -4.f);
    check(ring.read(left, right, 1) == 0);
};

// The whole engine on the stub source: load, start, pull render() as an audio
// thread would, and the stream that comes out is the reference audio — the
// replayed tokens through the inference thread's own Device, the decoder and
// the ring — sample for sample within the decoder's float tolerance.
auto tEngineMatchesReference = test("EDSL/Engine/EDSLEngine/replaysReference") = []
{
    const auto weights = findEdslWeights({});
    const auto reference = getDefaultReplayCodesPath();

    if (!hasDevice() || !std::filesystem::exists(weights)
        || !std::filesystem::exists(reference))
    {
        std::printf("    skipped: needs a GPU, %s and %s\n", weights.c_str(), reference.c_str());
        return;
    }

    auto expectedFile = SafeTensorsFile {reference};
    auto expected = expectedFile.data<float>("codec.audio_f32");
    const auto frames = (int) expectedFile.tensor("codec.audio_f32").shape[0];

    // As MagentaEngine plays: the third primed frame does not fit the 4096-
    // sample ring and is dropped (EDSLEngine::primeFrames), and the level is
    // the playback gain, half the codec's f32.
    const auto played = frames - 1;
    const auto total = played * SpectroStreamDecoder::samplesPerFrame;
    auto expectedAt = [&](int sample, int channel)
    {
        auto frame = sample / SpectroStreamDecoder::samplesPerFrame;
        auto source = frame < 2 ? frame : frame + 1;
        auto at = source * SpectroStreamDecoder::samplesPerFrame
                  + sample % SpectroStreamDecoder::samplesPerFrame;
        return SpectroStreamDecoder::playbackGain * expected[(size_t) (2 * at + channel)];
    };

    auto engine = EDSLEngine {makeOwned<ReplayTokenSource>(reference)};
    engine.setPrompt("musiccoca:1,2,3,4,5,6,7,8,9,10,11,12");
    check(engine.getPromptState() == PromptState::Ready, "the token override is taken");
    engine.setPrompt("funky drums");
    check(engine.getPromptState() == PromptState::Failed, "no text encoder yet");

    auto result = engine.load({});
    check(result.ok, result.error);

    if (!result.ok)
        return;

    for (auto round = 0; round < 2; ++round)
    {
        engine.start();
        check(engine.isRunning());

        auto left = sized(total);
        auto right = sized(total);
        auto got = 0;
        constexpr auto block = 480;
        const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(30);

        while (got < total && std::chrono::steady_clock::now() < giveUp)
        {
            // Only what is there, so the test measures content, not pacing.
            if (engine.getMetrics().bufferedSamples < block)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }

            auto count = std::min(block, total - got);
            check(engine.render(left.data() + got, right.data() + got, count));
            got += count;
        }

        engine.stop();
        check(got == total, "the whole reference came out");

        auto worst = 0.0;

        for (auto i = 0; i < total; ++i)
        {
            worst = std::max(worst, (double) std::abs(left[i] - expectedAt(i, 0)));
            worst = std::max(worst, (double) std::abs(right[i] - expectedAt(i, 1)));
        }

        std::printf("    round %d: %d frames through the engine, max abs vs reference %.3e\n",
                    round,
                    played,
                    worst);
        check(worst < 1e-4, "engine audio matches the reference");
    }

    // Stopped: silence, and not an underrun.
    float left[64], right[64];
    check(engine.render(left, right, 64) && left[0] == 0.f && right[63] == 0.f);

    engine.unload();
    check(!engine.isLoaded());
};

// A text prompt encodes on the prompt thread while frames keep coming.
auto tEnginePrompt = test("EDSL/Engine/EDSLEngine/encodesPrompts") = []
{
    const auto paths = getDefaultModelPaths();

    if (!hasDevice() || !MusicCoCaEncoder::isAvailable()
        || !std::filesystem::exists(findEdslWeights(paths))
        || !std::filesystem::exists(getDefaultReplayCodesPath()))
    {
        std::printf("    skipped: needs a GPU, the encoder, the weights and the codes\n");
        return;
    }

    auto engine = makeReplayEngine();
    engine.setPrompt("ambient pads with sub bass");
    check(engine.getPromptState() == PromptState::Failed, "nothing to encode with before load");

    auto result = engine.load(paths);
    check(result.ok, result.error);
    check(engine.canEncodePrompts(), engine.getPromptEncoderError());

    auto waitForPrompt = [&]
    {
        const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(10);

        while (engine.getPromptState() == PromptState::Encoding
               && std::chrono::steady_clock::now() < giveUp)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));

        return engine.getPromptState();
    };

    check(waitForPrompt() == PromptState::Ready, "the prompt set before load encodes after it");

    engine.start();
    engine.setPrompt("fast techno drums");
    check(engine.getPromptState() == PromptState::Encoding);

    // Generation carries on meanwhile: the ring keeps being refilled.
    float left[480], right[480];
    auto rendered = 0;
    const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(5);

    while (rendered < 20 && std::chrono::steady_clock::now() < giveUp)
    {
        if (engine.getMetrics().bufferedSamples >= 480)
        {
            engine.render(left, right, 480);
            ++rendered;
        }
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    check(rendered == 20);
    check(waitForPrompt() == PromptState::Ready);
    engine.stop();
    engine.unload();
};

auto tEngineMissingWeights =test("EDSL/Engine/EDSLEngine/reportsMissingWeights") = []
{
    auto engine = makeReplayEngine();
    auto result = engine.load({.model = "/nonexistent/weights.safetensors"});
    check(!result.ok && result.error.find("/nonexistent/weights.safetensors") != std::string::npos);
    check(!engine.isLoaded());

    float left[16], right[16];
    check(engine.render(left, right, 16) && left[0] == 0.f, "unloaded renders silence");
};

// What the EDSL engine does not do yet, it says so in its capabilities and
// refuses or ignores; the multi-slot prompts play the heaviest text slot.
// Needs neither a GPU nor weights: nothing here loads.
auto tEngineSurfaceStubs = test("EDSL/Engine/EDSLEngine/surfaceStubs") = []
{
    auto engine = makeReplayEngine();
    const auto capabilities = engine.getCapabilities();

    check(capabilities.temperature && capabilities.topK && capabilities.styleGuidance);
    check(capabilities.noteGuidance && capabilities.drumGuidance);
    check(!capabilities.multiplePrompts && !capabilities.audioPrompts);
    check(!capabilities.midiNotes && !capabilities.volume && !capabilities.contextSnapshots);
    check(!capabilities.silentPrefill && !capabilities.audioPrefill && !capabilities.reset);
    check(!capabilities.textPrompts, "no encoder before load");

    auto prompts = Prompts {};
    prompts[0] = {PromptKind::Text, "musiccoca:1,2,3,4,5,6,7,8,9,10,11,12", 0.2f};
    prompts[2] = {PromptKind::Text, "musiccoca:12,11,10,9,8,7,6,5,4,3,2,1", 0.9f};
    engine.setPrompts(prompts);

    check(engine.getPromptState(2) == PromptState::Ready, "the heaviest slot plays");
    check(engine.getPromptState(0) == PromptState::None);
    check(engine.getPromptState() == PromptState::Ready);
    check(engine.getPrompts()[0].weight == 0.2f);

    engine.setPromptWeights({0.9f, 0.f, 0.1f, 0.f, 0.f, 0.f});
    check(engine.getPromptState(0) == PromptState::Ready, "re-weighting moves it");
    check(engine.getPromptState(2) == PromptState::None);

    engine.setPrompt("musiccoca:1,1,1,1,1,1,1,1,1,1,1,1");
    check(engine.getPrompts() == makeSinglePrompt("musiccoca:1,1,1,1,1,1,1,1,1,1,1,1"));

    auto sampling = Sampling {};
    sampling.noteGuidance = 1.f;
    sampling.drumGuidance = 2.f;
    engine.setSampling(sampling);
    check(engine.getSampling() == sampling);

    auto playback = Playback {};
    playback.bufferSamples = 8192;
    engine.setPlayback(playback);
    check(engine.getPlayback().bufferSamples == EDSLEngine::ringSamples);

    check(!engine.saveContext().has_value());
    check(!engine.loadContext({1, 2, 3}).ok);
    check(!engine.prefillSilence().ok);
    float audio[4] = {};
    check(!engine.prefillAudio(audio, 2).ok);

    engine.noteOn(60);
    engine.allNotesOff();
    engine.reset();
    engine.resetToFactory();
    engine.resetUnderruns();
    check(engine.getMetrics().underruns == 0);
};
