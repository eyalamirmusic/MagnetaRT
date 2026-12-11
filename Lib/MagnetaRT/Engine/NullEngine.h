#pragma once

#include "Engine.h"

#include <array>
#include <atomic>
#include <mutex>

namespace MRT
{
// The engine where no model backend is built: it loads nothing, renders
// silence and keeps every setting it is given. It reports every capability,
// so a UI built against it has every control live. What createDefaultEngine()
// hands out off Apple Silicon, and what the tests drive the interface with.
//
// Its context is a fixed tag: saveContext() returns it, loadContext() takes
// only that, and the prefills succeed without changing anything.
class NullEngine final : public Engine
{
public:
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
    using Engine::getPromptState;

    void setSampling(const Sampling& sampling) override;
    Sampling getSampling() const override;

    void setGeneration(const Generation& generation) override;
    Generation getGeneration() const override;

    void noteOn(int note) noexcept override;
    void noteOff(int note) noexcept override;
    bool isNoteOn(int note) const;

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
    std::atomic<bool> running {false};
    std::array<std::atomic<bool>, midiNoteCount> notes {};

    mutable std::mutex settingsLock;
    Prompts prompts;
    Sampling sampling;
    Generation generation;
    Playback playback;
};
} // namespace MRT
