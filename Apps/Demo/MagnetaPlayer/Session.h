#pragma once

#include <MagnetaRT/MagnetaRT.h>

#include <MakeASound/MakeASound.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace MagnetaPlayer
{
// Whether there is a model to play: none yet, one being loaded on the worker,
// one loaded, or the last load failed and the message says why.
enum class ModelState
{
    Unloaded,
    Loading,
    Ready,
    Failed
};

// One prompt row of the MRT2 app, which is one engine slot: the rows are the
// slots in order, the slots past them empty. An audio row keeps its decoded
// clip, so a row that moves to another slot (one above it was removed) can be
// handed to the engine again there.
struct PromptEntry
{
    // Stable across moves; what the engine slot bookkeeping is keyed on.
    int id = 0;

    std::string text;
    float weight = 1.f;
    bool isAudio = false;
    int colorIndex = 0;

    // 16 kHz mono, at most MRT::audioPromptMaxSamples. Null while the file is
    // still being decoded.
    std::shared_ptr<const std::vector<float>> audio;
};

// Runs the engine's controller-thread calls - load, start/stop, context
// snapshots, prefill, audio prompts - one at a time on a thread of its own,
// in the order they were posted, and hands each one's result back to the UI
// thread through drain(). The engine wants those calls serialised by its
// caller; one queue is that, and keeps a seconds-long prefill from holding the
// window.
class ControllerQueue
{
public:
    ControllerQueue();
    ~ControllerQueue();

    using Job = std::function<void()>;

    // `job` runs on the worker; `done`, if any, on the UI thread in the first
    // drain after it.
    void post(Job job, Job done = {});

    // Runs every finished job's `done`. UI thread.
    void drain();

    // Whether anything posted has not finished.
    bool isBusy() const;

    // Stops taking jobs, drops the ones not started and waits for the one
    // running.
    void shutDown();

private:
    void run();

    struct Item
    {
        Job job;
        Job done;
    };

    mutable std::mutex lock;
    std::condition_variable wake;
    std::deque<Item> pending;
    std::vector<Job> finished;
    int unfinished = 0;
    bool stopping = false;
    std::thread worker;
};

// Which notes are held, from every source at once (the on-screen piano, the
// computer keyboard, a MIDI port), for the piano to draw. Lock-free: the MIDI
// callback writes it.
class HeldNotes
{
public:
    void press(int note) noexcept;
    void release(int note) noexcept;
    bool isHeld(int note) const noexcept;
    bool any() const noexcept;
    void clear() noexcept;

private:
    std::array<std::atomic<int>, MRT::midiNoteCount> counts {};
};

// A MIDI input to play from: the computer keyboard, or a MakeASound port.
struct MidiSource
{
    // -1 is the computer keyboard.
    int portId = -1;
    std::string name;
};

// Everything the window shows and nothing that draws it: the engine, the
// output device, the MIDI input and the worker for the slow calls.
//
// UI thread only, apart from the worker (ControllerQueue), the MIDI callback
// (which only calls the engine's lock-free noteOn/noteOff and HeldNotes) and
// the device callback inside Player.
class Session
{
public:
    explicit Session(MRT::ModelPaths initialPaths);
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Collects finished work, the device's and the MIDI ports' notifications.
    // From the window's timer.
    void tick();

    // ---- Model ------------------------------------------------------------

    // Loads on the worker; playback stops first. Ignored while loading.
    void load(const MRT::ModelPaths& pathsToLoad);
    ModelState getState() const { return state; }
    const std::string& getStateMessage() const { return message; }
    const MRT::ModelPaths& getPaths() const { return paths; }
    bool hasModel() const { return state == ModelState::Ready; }
    bool hasBackend() const { return MRT::hasModelBackend(); }
    std::string getEngineName() const { return engine->getName(); }
    MRT::Capabilities getCapabilities() const { return capabilities; }

    // The folders under $MAGENTA_HOME/magenta-rt-v3/models holding a model.
    std::vector<std::string> findLocalModels() const;
    std::string getModelsDirectory() const;

    // Called on the UI thread once a load has settled on Ready or Failed.
    std::function<void()> onModelSettled = [] {};

    // ---- Transport --------------------------------------------------------

    void togglePlayback();
    bool isPlaying() const { return playing; }

    // ---- Prompts ----------------------------------------------------------

    // The rows, in order, become the engine's slots.
    void setPrompts(const std::vector<PromptEntry>& rows);

    // Only the weights changed: no encoding, the same slots.
    void setPromptWeights(const std::vector<PromptEntry>& rows);

    // Where slot `slot`'s style is.
    MRT::PromptState getPromptState(int slot) const;

    // ---- Parameters -------------------------------------------------------

    void setSampling(const MRT::Sampling& sampling) { engine->setSampling(sampling); }
    MRT::Sampling getSampling() const { return engine->getSampling(); }
    void setGeneration(const MRT::Generation& generation)
    {
        engine->setGeneration(generation);
    }
    MRT::Generation getGeneration() const { return engine->getGeneration(); }
    void setPlayback(const MRT::Playback& playback) { engine->setPlayback(playback); }
    MRT::Playback getPlayback() const { return engine->getPlayback(); }

    // ---- Notes ------------------------------------------------------------

    void noteOn(int note);
    void noteOff(int note);
    const HeldNotes& getHeldNotes() const { return held; }

    // ---- Context ----------------------------------------------------------

    void reset();
    void resetToFactory();
    void saveBank(int slot);
    void loadBank(int slot);
    bool isBankFilled(int slot) const;
    void silentPrefill();

    // Decodes `path` on the worker and prefills from it; the clip is kept, so
    // reloadCustomPrefill() can prefill from it again.
    void prefillFromFile(const std::string& path);
    void reloadCustomPrefill();
    bool hasCustomPrefill() const { return customPrefill != nullptr; }

    using AudioClip = std::shared_ptr<const std::vector<float>>;

    // Decodes `path` for an audio prompt on the worker; `onDecoded` gets the
    // clip (null, and an error, on failure) on the UI thread.
    void decodeAudioPrompt(
        const std::string& path,
        std::function<void(AudioClip, const std::string& error)> onDecoded);

    // ---- MIDI -------------------------------------------------------------

    const std::vector<MidiSource>& getMidiSources() const { return midiSources; }
    const MidiSource& getSelectedMidiSource() const { return selectedMidi; }
    bool isComputerKeyboardSelected() const { return selectedMidi.portId < 0; }

    // -1 for the computer keyboard.
    void selectMidiSource(int portId);

    // ---- Status -----------------------------------------------------------

    MRT::StreamStatus getStreamStatus() const { return player.getStatus(); }
    MRT::EngineMetrics getMetrics() const;
    MRT::StereoLevels readLevels() { return player.readLevels(); }

    // The last thing that went wrong, or what the worker is doing; empty when
    // there is nothing to say.
    const std::string& getStatusText() const { return statusText; }
    bool isWorking() const { return controller.isBusy(); }

private:
    void refreshMidiSources();
    void say(std::string text);
    void postContextJob(std::string doing,
                        std::function<MRT::Result()> job,
                        std::string doneText);

    MRT::ModelPaths paths;
    ModelState state = ModelState::Unloaded;
    std::string message;
    std::string statusText;
    bool playing = false;
    bool playPending = false;
    MRT::Capabilities capabilities;

    // Declared in this order so the player - whose callback renders from the
    // engine - is destroyed, and its stream closed, before the engine is.
    MRT::OwningPointer<MRT::Engine> engine;
    MRT::Player player;

    HeldNotes held;

    MakeASound::MidiManager midi;
    std::vector<MidiSource> midiSources;
    MidiSource selectedMidi {-1, "Computer Keyboard"};

    // Which prompt row (by id) each engine slot holds audio for, as the
    // queued calls will leave it; -1 for none.
    std::array<int, MRT::maxPrompts> slotAudio {};
    int promptJobsInFlight = 0;

    AudioClip customPrefill;

    // Last: shut down first, so no job outlives the members it uses.
    ControllerQueue controller;
};
} // namespace MagnetaPlayer
