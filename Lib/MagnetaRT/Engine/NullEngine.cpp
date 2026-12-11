#include "NullEngine.h"

#include <algorithm>
#include <string_view>

namespace MRT
{
namespace
{
constexpr auto contextTag = std::string_view {"MagnetaRT null context 1"};

ContextSnapshot makeContextTag()
{
    return {contextTag.begin(), contextTag.end()};
}

bool isSlot(int slot)
{
    return slot >= 0 && slot < maxPrompts;
}

bool isNote(int note)
{
    return note >= 0 && note < midiNoteCount;
}
} // namespace

std::string NullEngine::getName() const
{
    return "silent (no model backend)";
}

Capabilities NullEngine::getCapabilities() const
{
    return Capabilities::all();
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

void NullEngine::setPrompts(const Prompts& promptsToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    prompts = promptsToUse;

    for (auto& slot: prompts)
        slot.weight = promptWeightRange.clamp(slot.weight);
}

Prompts NullEngine::getPrompts() const
{
    auto lock = std::scoped_lock {settingsLock};
    return prompts;
}

void NullEngine::setPromptWeights(const PromptWeights& weights)
{
    const auto value = clamped(weights);

    auto lock = std::scoped_lock {settingsLock};

    for (auto i = 0u; i < prompts.size(); ++i)
        prompts[i].weight = value[i];
}

void NullEngine::setAudioPrompt(int slot,
                                const std::string& name,
                                const float* samples,
                                int count)
{
    if (!isSlot(slot))
        return;

    auto lock = std::scoped_lock {settingsLock};
    auto& prompt = prompts[(size_t) slot];

    if (samples != nullptr && count > 0)
    {
        prompt.kind = PromptKind::Audio;
        prompt.text = name;
    }
    else
    {
        prompt.kind = PromptKind::Text;
        prompt.text.clear();
    }
}

PromptState NullEngine::getPromptState(int) const
{
    return PromptState::None;
}

void NullEngine::setSampling(const Sampling& samplingToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    sampling = clamped(samplingToUse);
}

Sampling NullEngine::getSampling() const
{
    auto lock = std::scoped_lock {settingsLock};
    return sampling;
}

void NullEngine::setGeneration(const Generation& generationToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    generation = clamped(generationToUse);
}

Generation NullEngine::getGeneration() const
{
    auto lock = std::scoped_lock {settingsLock};
    return generation;
}

void NullEngine::noteOn(int note) noexcept
{
    if (isNote(note))
        notes[(size_t) note].store(true, std::memory_order_relaxed);
}

void NullEngine::noteOff(int note) noexcept
{
    if (isNote(note))
        notes[(size_t) note].store(false, std::memory_order_relaxed);
}

bool NullEngine::isNoteOn(int note) const
{
    return isNote(note) && notes[(size_t) note].load(std::memory_order_relaxed);
}

void NullEngine::setPlayback(const Playback& playbackToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    playback = clamped(playbackToUse);
}

Playback NullEngine::getPlayback() const
{
    auto lock = std::scoped_lock {settingsLock};
    return playback;
}

void NullEngine::reset()
{
}

void NullEngine::resetToFactory()
{
}

std::optional<ContextSnapshot> NullEngine::saveContext()
{
    return makeContextTag();
}

Result NullEngine::loadContext(const ContextSnapshot& snapshot)
{
    if (snapshot != makeContextTag())
        return {false, "not a context this engine saved"};

    return {true, {}};
}

Result NullEngine::prefillSilence(int frames)
{
    if (frames <= 0)
        return {false, "nothing to prefill"};

    return {true, {}};
}

Result NullEngine::prefillAudio(const float* interleavedStereo, int frames)
{
    if (interleavedStereo == nullptr || frames <= 0)
        return {false, "no audio to prefill from"};

    return {true, {}};
}

bool NullEngine::render(float* left, float* right, int count) noexcept
{
    std::fill(left, left + count, 0.f);
    std::fill(right, right + count, 0.f);

    return true;
}

EngineMetrics NullEngine::getMetrics() const
{
    auto metrics = EngineMetrics {};
    metrics.bufferCapacity = getPlayback().bufferSamples;

    return metrics;
}

void NullEngine::resetUnderruns()
{
}
} // namespace MRT
