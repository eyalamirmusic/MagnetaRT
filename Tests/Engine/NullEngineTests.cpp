#include <MagnetaRT/Engine/NullEngine.h>
#include <MagnetaRT/Backends/Backends.h>
#include <NanoTest/NanoTest.h>

#include <array>
#include <thread>
#include <vector>

using namespace nano;
using namespace MRT;

auto tRendersSilence = test("NullEngine/rendersSilence") = []
{
    auto engine = NullEngine {};
    auto left = std::array<float, 64> {};
    auto right = std::array<float, 64> {};

    left.fill(1.f);
    right.fill(1.f);

    engine.start();
    check(engine.render(left.data(), right.data(), (int) left.size()));

    for (auto i = 0u; i < left.size(); ++i)
        check(left[i] == 0.f && right[i] == 0.f);
};

auto tRefusesToLoad = test("NullEngine/refusesToLoad") = []
{
    auto engine = NullEngine {};
    const auto result = engine.load({});

    check(!result.ok);
    check(!result.error.empty());
    check(!engine.isLoaded());
};

auto tKeepsClampedSampling = test("NullEngine/keepsClampedSampling") = []
{
    auto engine = NullEngine {};
    engine.setSampling({0.5f, 2000, 2.f, 9.f, 3.f});

    const auto sampling = engine.getSampling();
    check(sampling.temperature == 0.5f);
    check(sampling.topK == 1024);
    check(sampling.guidance == 2.f);
    check(sampling.noteGuidance == noteGuidanceRange.maximum);
    check(sampling.drumGuidance == 3.f);
};

auto tStartStop = test("NullEngine/startStop") = []
{
    auto engine = NullEngine {};
    check(!engine.isRunning());

    engine.start();
    check(engine.isRunning());

    engine.stop();
    check(!engine.isRunning());
};

auto tReportsEverything = test("NullEngine/capabilities") = []
{
    auto engine = NullEngine {};
    check(engine.getCapabilities() == Capabilities::all());
    check(Capabilities::all().audioPrefill && Capabilities::all().multiplePrompts);
    check(!Capabilities {}.textPrompts, "a default Capabilities can do nothing");
};

// The old single-prompt call is setPrompts() with one slot.
auto tSinglePromptIsSlotZero = test("NullEngine/singlePrompt") = []
{
    auto engine = NullEngine {};
    engine.setPrompt("ambient pads");

    check(engine.getPrompts() == makeSinglePrompt("ambient pads"));
    check(engine.getPromptState() == PromptState::None, "nothing encodes");
};

auto tKeepsPromptsAndWeights = test("NullEngine/prompts") = []
{
    auto engine = NullEngine {};

    auto prompts = Prompts {};
    prompts[0] = {PromptKind::Text, "funk bass", 0.8f};
    prompts[2] = {PromptKind::Text, "choir", 3.f};
    engine.setPrompts(prompts);

    auto kept = engine.getPrompts();
    check(kept[0].text == "funk bass" && kept[0].weight == 0.8f);
    check(kept[2].weight == 1.f, "weights are clamped");

    engine.setPromptWeights({0.1f, 0.f, 0.4f, 0.f, 0.f, 0.f});
    kept = engine.getPrompts();
    check(kept[0].weight == 0.1f && kept[2].weight == 0.4f);
    check(kept[0].text == "funk bass", "re-weighting keeps the texts");

    for (auto slot = -1; slot <= maxPrompts; ++slot)
        check(engine.getPromptState(slot) == PromptState::None);
};

auto tAudioPrompts = test("NullEngine/audioPrompts") = []
{
    auto engine = NullEngine {};
    const auto samples = std::vector<float>(1600, 0.25f);

    engine.setAudioPrompt(1, "loop.wav", samples.data(), (int) samples.size());
    check(engine.getPrompts()[1].kind == PromptKind::Audio);
    check(engine.getPrompts()[1].text == "loop.wav");

    engine.clearAudioPrompt(1);
    check(engine.getPrompts()[1].kind == PromptKind::Text);
    check(engine.getPrompts()[1].text.empty());

    engine.setAudioPrompt(maxPrompts, "nowhere", samples.data(), 4);
    engine.setAudioPrompt(-1, "nowhere", samples.data(), 4);
};

auto tKeepsGenerationAndPlayback = test("NullEngine/generationAndPlayback") = []
{
    auto engine = NullEngine {};

    auto generation = Generation {};
    generation.unmaskWidth = unmaskWidthSolo;
    generation.drumless = true;
    generation.onsetMode = OnsetMode::Unmask;
    generation.seedRotation = 12;
    engine.setGeneration(generation);
    check(engine.getGeneration() == generation);

    auto playback = Playback {};
    playback.volumeDecibels = -6.f;
    playback.mute = true;
    playback.midiGate = true;
    playback.bufferSamples = 8000;
    engine.setPlayback(playback);

    const auto kept = engine.getPlayback();
    check(kept.volumeDecibels == -6.f && kept.mute && kept.midiGate);
    check(kept.bufferSamples == 8192);
    check(engine.getMetrics().bufferCapacity == 8192);
};

auto tTracksNotes = test("NullEngine/notes") = []
{
    auto engine = NullEngine {};

    engine.noteOn(60);
    engine.noteOn(64);
    engine.noteOn(128);
    engine.noteOn(-1);
    check(engine.isNoteOn(60) && engine.isNoteOn(64));
    check(!engine.isNoteOn(128) && !engine.isNoteOn(-1));

    engine.noteOff(60);
    check(!engine.isNoteOn(60) && engine.isNoteOn(64));

    engine.allNotesOff();
    check(!engine.isNoteOn(64));
};

auto tContextRoundTrip = test("NullEngine/context") = []
{
    auto engine = NullEngine {};

    const auto snapshot = engine.saveContext();
    check(snapshot.has_value() && !snapshot->empty());
    check(engine.loadContext(*snapshot).ok);
    check(!engine.loadContext({1, 2, 3}).ok, "only its own context");

    check(engine.prefillSilence().ok);
    check(!engine.prefillSilence(0).ok);

    const auto audio = std::vector<float>(2 * engineSampleRate, 0.f);
    check(engine.prefillAudio(audio.data(), engineSampleRate).ok);
    check(!engine.prefillAudio(nullptr, 10).ok);

    engine.reset();
    engine.resetToFactory();
    engine.resetUnderruns();
    check(engine.getMetrics().underruns == 0);
};

// The setters from several threads at once while the "audio thread"
// renders: nothing to check but that it neither crashes nor deadlocks (and
// that TSan, where it runs, is quiet).
auto tSettersFromAnyThread = test("NullEngine/settersFromAnyThread") = []
{
    auto engine = NullEngine {};
    engine.start();

    auto writer = [&engine](int seed)
    {
        for (auto i = 0; i < 200; ++i)
        {
            engine.setSampling({(float) (i % 3), seed + i, 1.f, 2.f, 3.f});
            engine.setPromptWeights({(float) (i % 2), 0.5f, 0.f, 0.f, 0.f, 0.f});
            engine.noteOn(i % 128);
            engine.noteOff((i + 5) % 128);
        }
    };

    auto first = std::thread {writer, 1};
    auto second = std::thread {writer, 500};

    float left[256], right[256];

    for (auto i = 0; i < 200; ++i)
        engine.render(left, right, 256);

    first.join();
    second.join();

    check(engine.getSampling().topK >= 1);
};

// The factory hands out something whatever was built; constructing a
// MagentaEngine loads no model and touches no device.
auto tDefaultEngineExists = test("Backends/defaultEngineExists") = []
{
    auto engine = createDefaultEngine();
    check(engine != nullptr);
    check(!engine->getName().empty());
    check(!engine->isLoaded());
};
