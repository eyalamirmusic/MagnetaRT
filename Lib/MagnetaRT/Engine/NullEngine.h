#pragma once

#include "Engine.h"

#include <atomic>
#include <mutex>

namespace MRT
{
// The engine where no model backend is built: it loads nothing, renders
// silence and keeps the parameters it is given. What createDefaultEngine()
// hands out off Apple Silicon, and what the tests drive the interface with.
class NullEngine final : public Engine
{
public:
    std::string getName() const override;

    LoadResult load(const ModelPaths& paths) override;
    void unload() override;
    bool isLoaded() const override;

    void start() override;
    void stop() override;
    bool isRunning() const override;

    void setPrompt(const std::string& text) override;
    PromptState getPromptState() const override;

    void setSampling(const Sampling& sampling) override;
    Sampling getSampling() const override;

    bool render(float* left, float* right, int count) noexcept override;

    EngineMetrics getMetrics() const override;

private:
    std::atomic<bool> running {false};
    std::atomic<float> temperature {temperatureRange.defaultValue};
    std::atomic<int> topK {(int) topKRange.defaultValue};
    std::atomic<float> guidance {guidanceRange.defaultValue};

    mutable std::mutex promptLock;
    std::string prompt;
};
} // namespace MRT
