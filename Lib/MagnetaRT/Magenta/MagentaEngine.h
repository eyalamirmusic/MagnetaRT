#pragma once

#include <MagnetaRT/Engine/Engine.h>
#include <MagnetaRT/Core/Common.h>

#include <array>
#include <atomic>
#include <mutex>
#include <vector>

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
// without locking — applying volume, mute and the MIDI gate — and is what
// render() calls. What this adds is the Engine contract: a load that reports
// why it failed, settings that survive a reload, and start/stop that the app
// drives rather than load_model's auto-start.
//
// Everything else passes straight through, the way upstream's MRT2 app drives
// the runner: set_text_prompts only when a text changed, set_blend_weights
// always, set_audio_prompt_samples for audio slots, trigger_reset for reset,
// save_state / load_state for contexts (through a temporary file), and
// prefill_silence / prefill_state. Like the app's, saving a context also
// makes it the reset target, and the runner's blocking calls (context,
// prefill, reset to factory) restart its thread and refill its buffer,
// which may click.
//
// Both prefills need spectrostream_encoder.mlxfn (findPrefillEncoder): the
// silent one encodes silence once to learn the silent token. load() brings it
// up when there is one, and getCapabilities().silentPrefill / audioPrefill say
// so.
//
// setAudioPrompt() waits for an encode already in flight (see
// waitForPromptEncoder): magentart crashes otherwise.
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
    Capabilities getCapabilities() const override;

    LoadResult load(const ModelPaths& paths) override;
    void unload() override;
    bool isLoaded() const override;

    void start() override;
    void stop() override;
    bool isRunning() const override;

    void setPrompts(const Prompts& prompts) override;
    Prompts getPrompts() const override;
    void setPromptWeights(const PromptWeights& weights) override;
    void setAudioPrompt(int slot,
                        const std::string& name,
                        const float* samples,
                        int count) override;
    PromptState getPromptState(int slot) const override;
    PromptState getPromptState() const override;

    void setSampling(const Sampling& sampling) override;
    Sampling getSampling() const override;

    void setGeneration(const Generation& generation) override;
    Generation getGeneration() const override;

    void noteOn(int note) noexcept override;
    void noteOff(int note) noexcept override;

    void setPlayback(const Playback& playback) override;
    Playback getPlayback() const override;

    void reset() override;
    void resetToFactory() override;
    std::optional<ContextSnapshot> saveContext() override;
    Result loadContext(const ContextSnapshot& snapshot) override;
    Result prefillSilence(int frames = defaultSilentPrefillFrames) override;
    Result prefillAudio(const float* interleavedStereo, int frames) override;

    bool render(float* left, float* right, int count) noexcept override;

    EngineMetrics getMetrics() const override;
    void resetUnderruns() override;

private:
    // settingsLock held for all of these.
    void applyPrompts(bool force);
    void applySampling();
    void applyGeneration();
    void applyPlayback();
    void applyAudioPrompt(int slot);
    bool hasAudio(int slot) const;

    // Until the runner's MusicCoCa worker is idle (at most 10 s). No lock held.
    void waitForPromptEncoder() const;

    // After a runner call that restarts its thread whatever the engine's
    // state: back to what start()/stop() last asked for.
    void restoreRunState(bool succeeded);
    std::string drainLogs(const std::string& headline);

    OwningPointer<magentart::core::RealtimeRunner> runner;

    std::atomic<bool> loaded {false};
    std::atomic<bool> running {false};
    std::atomic<bool> prefillEncoderLoaded {false};

    // The user's settings, applied by every load().
    mutable std::mutex settingsLock;
    Prompts prompts;
    Sampling sampling;
    Generation generation;
    Playback playback;

    // Each audio slot's samples, already looped to audioPromptMaxSamples.
    std::array<std::vector<float>, maxPrompts> audioPrompts;

    // What set_text_prompts was last given, so weights alone do not encode.
    std::vector<std::string> sentTexts;
};
} // namespace MRT
