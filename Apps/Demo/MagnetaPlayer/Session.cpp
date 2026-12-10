#include "Session.h"

#include <utility>

namespace MagnetaPlayer
{
Session::Session(MRT::ModelPaths initialPaths, const std::string& initialPrompt)
    : paths(std::move(initialPaths))
    , engine(MRT::createDefaultEngine())
    , player(*engine)
{
    if (!hasBackend())
        message = engine->getName();
    else if (const auto missing = MRT::describeMissingFiles(paths); !missing.empty())
        message = missing + " - set the paths and press Load (see README)";
    else
        message = "no model loaded";

    setPrompt(initialPrompt);
}

// The worker is joined before the members go: it is inside engine->load(), and
// the engine is about to be destroyed.
Session::~Session()
{
    player.stop();
    joinLoader();
    engine->stop();
}

void Session::load(const MRT::ModelPaths& pathsToLoad)
{
    if (state == ModelState::Loading)
        return;

    stop();
    joinLoader();

    paths = pathsToLoad;
    state = ModelState::Loading;
    message = "loading model...";
    errorText.clear();
    loadFinished = false;

    loader = std::thread {[this, pathsForWorker = paths]
                          {
                              loadResult = engine->load(pathsForWorker);
                              loadFinished.store(true, std::memory_order_release);
                          }};
}

void Session::joinLoader()
{
    if (loader.joinable())
        loader.join();
}

void Session::tick()
{
    for (auto notification: player.drainNotifications())
        if (notification == MakeASound::DeviceNotification::Stopped)
            errorText = "the output device stopped on its own";

    if (state != ModelState::Loading
        || !loadFinished.load(std::memory_order_acquire))
        return;

    joinLoader();

    if (loadResult.ok)
    {
        state = ModelState::Ready;
        message = "model ready";
    }
    else
    {
        state = ModelState::Failed;
        message = "model failed to load";
        errorText = loadResult.error;
    }

    onModelSettled();
}

bool Session::play()
{
    if (!hasModel())
        return false;

    engine->start();

    if (const auto error = player.start(); error != MakeASound::Error::NoError)
    {
        engine->stop();
        errorText = "the output device did not open: " + MakeASound::getErrorMessage(error);

        return false;
    }

    errorText.clear();

    return true;
}

void Session::stop()
{
    player.stop();
    engine->stop();
}

bool Session::isPlaying() const
{
    return player.isRunning() && engine->isRunning();
}

void Session::setPrompt(const std::string& text)
{
    prompt = text;
    engine->setPrompt(text);
}

void Session::setSampling(const MRT::Sampling& sampling)
{
    engine->setSampling(sampling);
}

// The runner's metrics are atomics it publishes from its inference thread, but
// they are not asked for while the worker is inside load().
MRT::EngineMetrics Session::getMetrics() const
{
    if (state != ModelState::Ready)
        return {};

    return engine->getMetrics();
}
} // namespace MagnetaPlayer
