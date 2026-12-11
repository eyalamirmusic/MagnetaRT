#include "Session.h"

#include "Model/AudioFile.h"

#include <algorithm>
#include <filesystem>
#include <utility>

namespace MagnetaPlayer
{
// ---- ControllerQueue ------------------------------------------------------

ControllerQueue::ControllerQueue()
    : worker([this] { run(); })
{
}

ControllerQueue::~ControllerQueue()
{
    shutDown();
}

void ControllerQueue::post(Job job, Job done)
{
    {
        auto guard = std::scoped_lock {lock};

        if (stopping)
            return;

        pending.push_back({std::move(job), std::move(done)});
        ++unfinished;
    }

    wake.notify_one();
}

void ControllerQueue::drain()
{
    auto ready = std::vector<Job> {};

    {
        auto guard = std::scoped_lock {lock};
        ready.swap(finished);
    }

    for (auto& done: ready)
        if (done)
            done();
}

bool ControllerQueue::isBusy() const
{
    auto guard = std::scoped_lock {lock};
    return unfinished > 0;
}

void ControllerQueue::shutDown()
{
    {
        auto guard = std::scoped_lock {lock};
        stopping = true;
        pending.clear();
    }

    wake.notify_one();

    if (worker.joinable())
        worker.join();
}

void ControllerQueue::run()
{
    while (true)
    {
        auto item = Item {};

        {
            auto guard = std::unique_lock {lock};
            wake.wait(guard, [this] { return stopping || !pending.empty(); });

            if (stopping)
                return;

            item = std::move(pending.front());
            pending.pop_front();
        }

        item.job();

        auto guard = std::scoped_lock {lock};
        finished.push_back(std::move(item.done));
        --unfinished;
    }
}

// ---- HeldNotes ------------------------------------------------------------

void HeldNotes::press(int note) noexcept
{
    if (note >= 0 && note < MRT::midiNoteCount)
        counts[(size_t) note].fetch_add(1, std::memory_order_relaxed);
}

void HeldNotes::release(int note) noexcept
{
    if (note < 0 || note >= MRT::midiNoteCount)
        return;

    auto& count = counts[(size_t) note];
    auto current = count.load(std::memory_order_relaxed);

    while (current > 0
           && !count.compare_exchange_weak(current, current - 1,
                                           std::memory_order_relaxed))
    {
    }
}

bool HeldNotes::isHeld(int note) const noexcept
{
    if (note < 0 || note >= MRT::midiNoteCount)
        return false;

    return counts[(size_t) note].load(std::memory_order_relaxed) > 0;
}

bool HeldNotes::any() const noexcept
{
    return std::any_of(counts.begin(),
                       counts.end(),
                       [](const auto& count)
                       { return count.load(std::memory_order_relaxed) > 0; });
}

void HeldNotes::clear() noexcept
{
    for (auto& count: counts)
        count.store(0, std::memory_order_relaxed);
}

// ---- Session --------------------------------------------------------------

Session::Session(MRT::ModelPaths initialPaths)
    : paths(std::move(initialPaths))
    , engine(MRT::createDefaultEngine())
    , player(*engine)
{
    slotAudio.fill(-1);
    capabilities = engine->getCapabilities();

    if (!hasBackend())
        message = engine->getName();
    else if (const auto missing = MRT::describeMissingFiles(paths); !missing.empty())
        message = missing + " - choose a model (see README)";
    else
        message = "no model loaded";

    refreshMidiSources();
}

// The worker first: it may be inside a call on the engine, which is about to
// be stopped and destroyed.
Session::~Session()
{
    controller.shutDown();
    midi.closeAllInputs();
    player.stop();
    engine->stop();
}

void Session::say(std::string text)
{
    statusText = std::move(text);
}

void Session::tick()
{
    controller.drain();

    for (auto notification: player.drainNotifications())
        if (notification == MakeASound::DeviceNotification::Stopped && playing)
            say("the output device stopped on its own");

    auto portsChanged = false;

    for (auto notification: midi.drainNotifications())
        if (notification == MakeASound::MidiNotification::PortAdded
            || notification == MakeASound::MidiNotification::PortRemoved)
            portsChanged = true;

    if (!portsChanged)
        return;

    refreshMidiSources();

    const auto stillThere =
        selectedMidi.portId < 0
        || std::any_of(midiSources.begin(),
                       midiSources.end(),
                       [this](const auto& source)
                       { return source.portId == selectedMidi.portId; });

    if (!stillThere)
        selectMidiSource(-1);
}

// ---- Model ----------------------------------------------------------------

std::string Session::getModelsDirectory() const
{
    return (std::filesystem::path(MRT::getMagentaHome()) / "models").string();
}

std::vector<std::string> Session::findLocalModels() const
{
    auto names = std::vector<std::string> {};
    auto error = std::error_code {};

    for (const auto& entry:
         std::filesystem::directory_iterator(getModelsDirectory(), error))
    {
        if (entry.is_directory(error)
            && !MRT::findModelFile(entry.path().string()).empty())
            names.push_back(entry.path().filename().string());
    }

    std::sort(names.begin(), names.end());
    return names;
}

void Session::load(const MRT::ModelPaths& pathsToLoad)
{
    if (state == ModelState::Loading)
        return;

    if (playing)
        togglePlayback();

    paths = pathsToLoad;
    state = ModelState::Loading;
    message = "loading model...";
    say({});

    auto result = std::make_shared<MRT::LoadResult>();

    controller.post([this, result, pathsForWorker = paths]
                    { *result = engine->load(pathsForWorker); },
                    [this, result]
                    {
                        capabilities = engine->getCapabilities();

                        if (result->ok)
                        {
                            state = ModelState::Ready;
                            message = "model ready";
                        }
                        else
                        {
                            state = ModelState::Failed;
                            message = "model failed to load";
                            say(result->error);
                        }

                        onModelSettled();
                    });
}

// ---- Transport ------------------------------------------------------------

// Engine first, then the stream; the stream closed first, then the engine.
void Session::togglePlayback()
{
    if (playPending)
        return;

    if (!playing && !hasModel())
        return;

    playPending = true;

    if (playing)
    {
        controller.post(
            [this]
            {
                player.stop();
                engine->stop();
            },
            [this]
            {
                playing = false;
                playPending = false;
                held.clear();
            });

        return;
    }

    auto error = std::make_shared<MakeASound::Error>(MakeASound::Error::NoError);

    controller.post(
        [this, error]
        {
            engine->start();
            *error = player.start();

            if (*error != MakeASound::Error::NoError)
                engine->stop();
        },
        [this, error]
        {
            playPending = false;
            playing = *error == MakeASound::Error::NoError;

            if (playing)
                say({});
            else
                say("the output device did not open: "
                    + MakeASound::getErrorMessage(*error));
        });
}

// ---- Prompts --------------------------------------------------------------

void Session::setPrompts(const std::vector<PromptEntry>& rows)
{
    struct AudioCall
    {
        int slot;
        std::string name;
        AudioClip clip;
    };

    auto prompts = MRT::Prompts {};
    auto audioCalls = std::vector<AudioCall> {};

    for (auto slot = 0; slot < MRT::maxPrompts; ++slot)
    {
        auto& prompt = prompts[(size_t) slot];

        if (slot >= (int) rows.size())
        {
            slotAudio[(size_t) slot] = -1;
            continue;
        }

        const auto& row = rows[(size_t) slot];

        if (row.isAudio && row.audio != nullptr)
        {
            prompt = {MRT::PromptKind::Audio, row.text, row.weight};

            if (slotAudio[(size_t) slot] != row.id)
            {
                audioCalls.push_back({slot, row.text, row.audio});
                slotAudio[(size_t) slot] = row.id;
            }
        }
        else if (row.isAudio)
        {
            // Still being decoded: an empty slot until the clip arrives.
            slotAudio[(size_t) slot] = -1;
        }
        else
        {
            prompt = {MRT::PromptKind::Text, row.text, row.weight};
            slotAudio[(size_t) slot] = -1;
        }
    }

    if (audioCalls.empty() && promptJobsInFlight == 0)
    {
        engine->setPrompts(prompts);
        return;
    }

    // Through the queue, behind any audio call already in it, so the slots end
    // up as the last call said whatever order the worker gets to them in.
    ++promptJobsInFlight;

    controller.post(
        [this, prompts, audioCalls]
        {
            for (const auto& call: audioCalls)
                engine->setAudioPrompt(call.slot,
                                       call.name,
                                       call.clip->data(),
                                       (int) call.clip->size());

            engine->setPrompts(prompts);
        },
        [this] { --promptJobsInFlight; });
}

void Session::setPromptWeights(const std::vector<PromptEntry>& rows)
{
    auto weights = MRT::PromptWeights {};

    for (auto slot = 0u; slot < rows.size() && slot < weights.size(); ++slot)
        weights[slot] = rows[slot].isAudio && rows[slot].audio == nullptr
                            ? 0.f
                            : rows[slot].weight;

    if (promptJobsInFlight == 0)
    {
        engine->setPromptWeights(weights);
        return;
    }

    ++promptJobsInFlight;
    controller.post([this, weights] { engine->setPromptWeights(weights); },
                    [this] { --promptJobsInFlight; });
}

MRT::PromptState Session::getPromptState(int slot) const
{
    if (!capabilities.perPromptState)
        return engine->getPromptState();

    return engine->getPromptState(slot);
}

// ---- Notes ----------------------------------------------------------------

void Session::noteOn(int note)
{
    engine->noteOn(note);
    held.press(note);
}

void Session::noteOff(int note)
{
    engine->noteOff(note);
    held.release(note);
}

// ---- Context --------------------------------------------------------------

void Session::postContextJob(std::string doing,
                             std::function<MRT::Result()> job,
                             std::string doneText)
{
    say(std::move(doing));

    auto result = std::make_shared<MRT::Result>();

    controller.post([result, job = std::move(job)] { *result = job(); },
                    [this, result, doneText = std::move(doneText)]
                    { say(result->ok ? doneText : result->error); });
}

void Session::reset()
{
    engine->reset();
}

void Session::resetToFactory()
{
    postContextJob(
        "resetting to the model's initial state...",
        [this]
        {
            engine->resetToFactory();
            return MRT::Result {true, {}};
        },
        {});
}

void Session::saveBank(int slot)
{
    const auto path = MRT::getContextSlotPath(slot);

    postContextJob(
        "saving bank " + std::to_string(slot + 1) + "...",
        [this, path]
        {
            const auto snapshot = engine->saveContext();

            if (!snapshot)
                return MRT::Result {false, "this engine cannot save its context"};

            if (!MRT::writeContextFile(path, *snapshot))
                return MRT::Result {false, "could not write " + path};

            return MRT::Result {true, {}};
        },
        {});
}

void Session::loadBank(int slot)
{
    const auto path = MRT::getContextSlotPath(slot);

    postContextJob(
        "loading bank " + std::to_string(slot + 1) + "...",
        [this, path]
        {
            const auto snapshot = MRT::readContextFile(path);

            if (!snapshot)
                return MRT::Result {false, "could not read " + path};

            return engine->loadContext(*snapshot);
        },
        {});
}

bool Session::isBankFilled(int slot) const
{
    return MRT::hasContextFile(MRT::getContextSlotPath(slot));
}

void Session::silentPrefill()
{
    postContextJob("filling the context with silence...",
                   [this] { return engine->prefillSilence(); },
                   {});
}

void Session::prefillFromFile(const std::string& path)
{
    say("prefilling from " + fileNameOf(path) + "...");

    auto clip = std::make_shared<std::vector<float>>();
    auto result = std::make_shared<MRT::Result>();

    controller.post(
        [this, path, clip, result]
        {
            auto decoded = decodePrefillAudio(path);

            if (!decoded.ok())
            {
                *result = {false, decoded.error};
                return;
            }

            *clip = std::move(decoded.samples);
            *result = engine->prefillAudio(clip->data(),
                                           (int) clip->size() / MRT::engineChannels);
        },
        [this, clip, result]
        {
            // Only a clip the engine took: one it refused (too short, say)
            // would fail again from the custom bank.
            if (result->ok && !clip->empty())
                customPrefill = clip;

            say(result->ok ? std::string {} : result->error);
        });
}

void Session::reloadCustomPrefill()
{
    if (!customPrefill)
        return;

    auto clip = customPrefill;

    postContextJob(
        "prefilling from the custom bank...",
        [this, clip]
        {
            return engine->prefillAudio(clip->data(),
                                        (int) clip->size() / MRT::engineChannels);
        },
        {});
}

void Session::decodeAudioPrompt(
    const std::string& path,
    std::function<void(AudioClip, const std::string&)> onDecoded)
{
    auto decoded = std::make_shared<DecodedAudio>();

    controller.post([path, decoded] { *decoded = MagnetaPlayer::decodeAudioPrompt(path); },
                    [decoded, onDecoded = std::move(onDecoded)]
                    {
                        if (!decoded->ok())
                        {
                            onDecoded(nullptr, decoded->error);
                            return;
                        }

                        onDecoded(std::make_shared<const std::vector<float>>(
                                      std::move(decoded->samples)),
                                  {});
                    });
}

// ---- MIDI -----------------------------------------------------------------

void Session::refreshMidiSources()
{
    midiSources.clear();

    for (const auto& port: midi.getInputPorts())
        midiSources.push_back({port.id, port.name});
}

void Session::selectMidiSource(int portId)
{
    midi.closeAllInputs();
    engine->allNotesOff();
    held.clear();

    selectedMidi = {-1, "Computer Keyboard"};

    if (portId < 0)
        return;

    const auto found = std::find_if(midiSources.begin(),
                                    midiSources.end(),
                                    [portId](const auto& source)
                                    { return source.portId == portId; });

    if (found == midiSources.end())
        return;

    // The MIDI thread's: the engine's note calls and HeldNotes are lock-free.
    const auto error = midi.openInput(
        portId,
        [this](const MakeASound::MidiMessage& message)
        {
            const auto& bytes = message.bytes;

            if (bytes.size() < 3)
                return;

            const auto kind = bytes[0] & 0xF0;
            const auto note = (int) (bytes[1] & 0x7F);
            const auto velocity = bytes[2] & 0x7F;

            if (kind == 0x90 && velocity > 0)
            {
                engine->noteOn(note);
                held.press(note);
            }
            else if (kind == 0x80 || kind == 0x90)
            {
                engine->noteOff(note);
                held.release(note);
            }
        });

    if (error != MakeASound::Error::NoError)
    {
        say("could not open " + found->name + ": "
            + MakeASound::getErrorMessage(error));
        return;
    }

    selectedMidi = *found;
}

// ---- Status ---------------------------------------------------------------

// Not asked for while the worker is inside load().
MRT::EngineMetrics Session::getMetrics() const
{
    if (state != ModelState::Ready)
        return {};

    return engine->getMetrics();
}
} // namespace MagnetaPlayer
