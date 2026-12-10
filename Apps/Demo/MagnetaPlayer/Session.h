#pragma once

#include <MagnetaRT/MagnetaRT.h>

#include <atomic>
#include <functional>
#include <string>
#include <thread>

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

// Everything the window shows and nothing that draws it: the engine, the
// output device, and the worker that loads a model without holding the window.
//
// Main thread only, apart from that worker and the device callback inside
// Player. The worker touches only the engine's load(), and only while the
// state says Loading, which keeps Play away from it; tick() collects it.
class Session
{
public:
    Session(MRT::ModelPaths initialPaths, const std::string& initialPrompt);
    ~Session();

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    // Called on the main thread once a load has settled on Ready or Failed.
    std::function<void()> onModelSettled = [] {};

    // Starts loading on the worker. Stops playback first; ignored while a load
    // is already running.
    void load(const MRT::ModelPaths& pathsToLoad);

    // Collects a finished load and drains the device's notifications. Called
    // from the window's timer.
    void tick();

    ModelState getState() const { return state; }
    const std::string& getStateMessage() const { return message; }
    const MRT::ModelPaths& getPaths() const { return paths; }
    bool hasModel() const { return state == ModelState::Ready; }
    bool hasBackend() const { return MRT::hasModelBackend(); }
    std::string getEngineName() const { return engine->getName(); }

    // Engine first, then the stream; the stream closed first, then the engine.
    bool play();
    void stop();
    bool isPlaying() const;

    void setPrompt(const std::string& text);
    const std::string& getPrompt() const { return prompt; }
    MRT::PromptState getPromptState() const { return engine->getPromptState(); }

    void setSampling(const MRT::Sampling& sampling);
    MRT::Sampling getSampling() const { return engine->getSampling(); }

    MRT::StreamStatus getStreamStatus() const { return player.getStatus(); }
    MRT::EngineMetrics getMetrics() const;

    const std::string& getLastError() const { return errorText; }

private:
    void joinLoader();

    MRT::ModelPaths paths;
    ModelState state = ModelState::Unloaded;
    std::string message;
    std::string errorText;
    std::string prompt;

    // Declared in this order so the player — whose callback renders from the
    // engine — is destroyed, and its stream closed, before the engine is.
    MRT::OwningPointer<MRT::Engine> engine;
    MRT::Player player;

    std::thread loader;
    std::atomic<bool> loadFinished {false};
    MRT::LoadResult loadResult;
};
} // namespace MagnetaPlayer
