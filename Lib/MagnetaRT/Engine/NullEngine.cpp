#include "NullEngine.h"

#include <algorithm>

namespace MRT
{
std::string NullEngine::getName() const
{
    return "silent (no model backend)";
}

LoadResult NullEngine::load(const ModelPaths&)
{
    return {false,
            "no model backend in this build: Magenta RealTime needs an Apple "
            "Silicon Mac"};
}

void NullEngine::unload()
{
    stop();
}

bool NullEngine::isLoaded() const
{
    return false;
}

void NullEngine::start()
{
    running = true;
}

void NullEngine::stop()
{
    running = false;
}

bool NullEngine::isRunning() const
{
    return running;
}

void NullEngine::setPrompt(const std::string& text)
{
    auto lock = std::scoped_lock {promptLock};
    prompt = text;
}

PromptState NullEngine::getPromptState() const
{
    return PromptState::None;
}

void NullEngine::setSampling(const Sampling& sampling)
{
    const auto value = clamped(sampling);

    temperature = value.temperature;
    topK = value.topK;
    guidance = value.guidance;
}

Sampling NullEngine::getSampling() const
{
    return {temperature, topK, guidance};
}

bool NullEngine::render(float* left, float* right, int count) noexcept
{
    std::fill(left, left + count, 0.f);
    std::fill(right, right + count, 0.f);

    return true;
}

EngineMetrics NullEngine::getMetrics() const
{
    return {};
}
} // namespace MRT
