#include <MagnetaRT/Backends/Backends.h>
#include <MagnetaRT/Engine/ModelFiles.h>
#include <NanoTest/NanoTest.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <thread>
#include <vector>

using namespace nano;
using namespace MRT;

// The Engine surface on the Magenta backend, with the real model: skipped
// where the backend is not built or the weights are not at the default
// location (getDefaultModelPaths, i.e. $MAGENTA_HOME/magenta-rt-v3).

namespace
{
using Clock = std::chrono::steady_clock;

// Null when there is nothing to test with, having said why.
OwningPointer<Engine> makeMagentaEngine()
{
    if (!hasEngine(EngineKind::Magenta))
    {
        std::printf("    skipped: the Magenta backend is not in this build\n");
        return nullptr;
    }

    if (const auto missing = describeMissingFiles(getDefaultModelPaths()); !missing.empty())
    {
        std::printf("    skipped: %s\n", missing.c_str());
        return nullptr;
    }

    return createEngine(EngineKind::Magenta);
}

PromptState waitWhileEncoding(const Engine& engine, int slot = -1, double seconds = 30.0)
{
    const auto give = Clock::now() + std::chrono::duration<double>(seconds);

    auto state = [&] { return slot < 0 ? engine.getPromptState() : engine.getPromptState(slot); };

    while (Clock::now() < give && state() == PromptState::Encoding)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

    return state();
}

// Pulls render() at real-time pace, as an audio callback would, and returns
// the RMS of what came out.
double renderFor(Engine& engine, double seconds)
{
    constexpr auto block = 960;
    auto left = std::vector<float>(block);
    auto right = std::vector<float>(block);
    auto sumOfSquares = 0.0;
    auto count = 0.0;

    const auto blocks = (int) (seconds * engineSampleRate / block);
    auto deadline = Clock::now();

    for (auto i = 0; i < blocks; ++i)
    {
        deadline += std::chrono::microseconds(1000000LL * block / engineSampleRate);
        std::this_thread::sleep_until(deadline);
        engine.render(left.data(), right.data(), block);

        for (auto j = 0; j < block; ++j)
            sumOfSquares += (double) left[(size_t) j] * left[(size_t) j]
                            + (double) right[(size_t) j] * right[(size_t) j];

        count += 2 * block;
    }

    return count > 0 ? std::sqrt(sumOfSquares / count) : 0.0;
}
} // namespace

auto tCapabilitiesBeforeLoad = test("MagentaEngine/capabilitiesBeforeLoad") = []
{
    if (!hasEngine(EngineKind::Magenta))
    {
        std::printf("    skipped: the Magenta backend is not in this build\n");
        return;
    }

    auto engine = createEngine(EngineKind::Magenta);
    const auto capabilities = engine->getCapabilities();

    check(capabilities.multiplePrompts && capabilities.audioPrompts);
    check(capabilities.noteGuidance && capabilities.contextSnapshots);
    check(!capabilities.audioPrefill, "no encoder before load");

    // Settings before load are kept, and the context calls refuse politely.
    engine->setSampling({0.9f, 60, 2.f, 1.f, 3.f});
    check(engine->getSampling() == Sampling {0.9f, 60, 2.f, 1.f, 3.f});
    check(!engine->saveContext().has_value());
    check(!engine->prefillSilence().ok);
    check(!engine->loadContext({1, 2, 3}).ok);
    engine->reset();
    engine->resetToFactory();
    engine->noteOn(60);
    engine->noteOff(60);
};

auto tTheWholeSurface = test("MagentaEngine/wholeSurface") = []
{
    auto engine = makeMagentaEngine();

    if (engine == nullptr)
        return;

    // Two text slots before load: load() applies them.
    auto prompts = Prompts {};
    prompts[0] = {PromptKind::Text, "funk bass and drums", 0.7f};
    prompts[1] = {PromptKind::Text, "ambient synth pads", 0.3f};
    engine->setPrompts(prompts);

    auto playback = Playback {};
    playback.volumeDecibels = -3.f;
    engine->setPlayback(playback);

    const auto loaded = engine->load(getDefaultModelPaths());
    check(loaded.ok, loaded.error);

    if (!loaded.ok)
        return;

    const auto encoded = waitWhileEncoding(*engine);
    check(encoded == PromptState::Ready);
    check(engine->getPromptState(0) == PromptState::Ready);
    check(engine->getPromptState(1) == PromptState::Ready);
    check(engine->getPromptState(2) == PromptState::None, "an empty slot");

    // Re-weighting alone encodes nothing.
    engine->setPromptWeights({0.2f, 0.8f, 0.f, 0.f, 0.f, 0.f});
    check(engine->getPromptState() == PromptState::Ready);
    check(engine->getPrompts()[1].weight == 0.8f);

    auto generation = Generation {};
    generation.seedRotation = 3;
    generation.onsetMode = OnsetMode::Unmask;
    engine->setGeneration(generation);
    check(engine->getGeneration() == generation);

    engine->start();
    check(engine->isRunning());
    check(renderFor(*engine, 1.5) > 1e-4, "it plays");

    const auto metrics = engine->getMetrics();
    check(metrics.frameMilliseconds > 0.f);
    check(metrics.bufferCapacity == defaultBufferSamples);

    engine->noteOn(60);
    engine->noteOn(64);
    renderFor(*engine, 0.2);
    engine->allNotesOff();

    // A snapshot of the context, and back.
    const auto snapshot = engine->saveContext();
    check(snapshot.has_value() && snapshot->size() > 1000);

    if (snapshot)
    {
        const auto restored = engine->loadContext(*snapshot);
        check(restored.ok, restored.error);
        check(engine->isRunning());
    }

    const auto refused = engine->loadContext({'n', 'o', 't', ' ', 'a', ' ', 'c', 't', 'x'});
    check(!refused.ok, "not a context");
    check(engine->isRunning());

    // Reset and factory reset while running.
    engine->reset();
    engine->resetToFactory();
    check(engine->isRunning());
    check(renderFor(*engine, 1.0) > 1e-4, "it plays after the resets");

    engine->resetUnderruns();
    check(engine->getMetrics().underruns == 0);

    const auto canPrefill = engine->getCapabilities().silentPrefill;

    if (canPrefill)
    {
        // A short silent prefill while running carries on playing: quietly
        // at first (out of 2 s of silent context the music has taken about a
        // second to come back), so the check is on the third second.
        const auto prefilled = engine->prefillSilence(50);
        check(prefilled.ok, prefilled.error);
        check(engine->isRunning());
        renderFor(*engine, 2.0);
        check(renderFor(*engine, 1.0) > 1e-4, "it plays after the prefill");
    }

    engine->stop();

    float left[64], right[64];
    left[0] = right[0] = 1.f;
    engine->render(left, right, 64);
    check(left[0] == 0.f && right[0] == 0.f, "silence while stopped");

    if (canPrefill)
    {
        // ...and stopped, leaves it stopped.
        check(engine->prefillSilence(50).ok);
        check(!engine->isRunning());
    }
    else
    {
        std::printf("    (prefills not checked: no %s)\n", prefillEncoderName);
        check(!engine->prefillSilence(50).ok);
    }

    if (engine->getCapabilities().audioPrefill)
    {
        auto audio = std::vector<float>((size_t) 2 * 4 * engineSampleRate);

        for (auto i = 0u; i < audio.size() / 2; ++i)
            audio[2 * i] = audio[2 * i + 1] =
                0.3f * (float) std::sin(2.0 * 3.14159265358979 * 220.0 * i / engineSampleRate);

        const auto fromAudio = engine->prefillAudio(audio.data(), 4 * engineSampleRate);
        check(fromAudio.ok, fromAudio.error);
        check(!engine->isRunning());
        check(!engine->prefillAudio(audio.data(), 2 * engineSampleRate).ok, "2 s is too short");

        // ...and the prefilled state is where it starts.
        engine->start();
        check(renderFor(*engine, 1.5) > 1e-4, "it plays after the audio prefill");
        engine->stop();
    }
    else
    {
        check(!engine->prefillAudio(left, 64).ok);
    }

    engine->unload();
    check(!engine->isLoaded());
};

// An audio slot beside a text one, then back to text.
auto tAudioPrompt = test("MagentaEngine/audioPrompt") = []
{
    auto engine = makeMagentaEngine();

    if (engine == nullptr)
        return;

    const auto loaded = engine->load(getDefaultModelPaths());
    check(loaded.ok, loaded.error);

    if (!loaded.ok)
        return;

    // The text is still encoding when the audio arrives: the case magentart
    // crashes on unless the engine waits (MagentaEngine::waitForPromptEncoder).
    auto prompts = Prompts {};
    prompts[0] = {PromptKind::Text, "jazz piano", 0.5f};
    prompts[3].weight = 0.5f;
    engine->setPrompts(prompts);

    // Two seconds of a chord at 16 kHz, looped to ten by the engine.
    auto clip = std::vector<float>((size_t) 2 * audioPromptSampleRate);

    for (auto i = 0u; i < clip.size(); ++i)
    {
        const auto t = (double) i / audioPromptSampleRate;
        clip[i] = 0.2f
                  * (float) (std::sin(2.0 * 3.14159265358979 * 220.0 * t)
                             + std::sin(2.0 * 3.14159265358979 * 277.2 * t)
                             + std::sin(2.0 * 3.14159265358979 * 329.6 * t));
    }

    engine->setAudioPrompt(3, "chord.wav", clip.data(), (int) clip.size());
    check(engine->getPrompts()[3].kind == PromptKind::Audio);
    check(engine->getPrompts()[3].text == "chord.wav");

    // And the other way round: a new text while the audio encodes.
    prompts = engine->getPrompts();
    prompts[1] = {PromptKind::Text, "deep house drums", 0.4f};
    engine->setPrompts(prompts);
    check(engine->getPrompts()[3].kind == PromptKind::Audio, "the audio slot stays audio");

    check(waitWhileEncoding(*engine) == PromptState::Ready);
    check(engine->getPromptState(3) == PromptState::Ready);
    check(engine->getPromptState(0) == PromptState::Ready);
    check(engine->getPromptState(1) == PromptState::Ready);

    // A second clip into the same slot right after a text change.
    prompts[0].text = "bossa nova guitar";
    engine->setPrompts(prompts);
    engine->setAudioPrompt(3, "chord2.wav", clip.data(), (int) clip.size() / 2);
    check(waitWhileEncoding(*engine) == PromptState::Ready);
    check(engine->getPromptState(3) == PromptState::Ready);
    check(engine->getPrompts()[3].text == "chord2.wav");

    engine->clearAudioPrompt(3);
    check(engine->getPrompts()[3].kind == PromptKind::Text);
    check(engine->getPromptState(3) == PromptState::None);
};
