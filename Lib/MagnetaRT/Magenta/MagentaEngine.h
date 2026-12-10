#pragma once

#include <MagnetaRT/Engine/Engine.h>
#include <MagnetaRT/Core/Common.h>

#include <atomic>
#include <mutex>

namespace magentart::core
{
class RealtimeRunner;
}

namespace MRT
{
// Magenta RealTime, through Google's magentart::core.
//
// A thin layer over its RealtimeRunner, which already is the real-time part:
// an inference thread calling MLXEngine::generate_frame at 25 Hz into a pair of
// lock-free SPSC ring buffers, and read_audio_stereo, which copies out of them
// without locking and is what render() calls. What this adds is the Engine
// contract — a load that reports why it failed, a prompt and sampling that
// survive a reload, and start/stop that the app drives rather than load_model's
// auto-start.
//
// The runner is behind a pointer so nothing that includes this header sees MLX.
class MagentaEngine final : public Engine
{
public:
    MagentaEngine();
    ~MagentaEngine() override;

    MagentaEngine(const MagentaEngine&) = delete;
    MagentaEngine& operator=(const MagentaEngine&) = delete;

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
    void applyPrompt(const std::string& text);
    void applySampling(const Sampling& sampling);
    std::string drainLogs(const std::string& headline);

    OwningPointer<magentart::core::RealtimeRunner> runner;

    std::atomic<bool> loaded {false};
    std::atomic<bool> running {false};

    // What the next load() applies: the prompt and sampling are the user's,
    // not the model's, and outlive a reload.
    mutable std::mutex settingsLock;
    std::string prompt;
    Sampling sampling;
};
} // namespace MRT
