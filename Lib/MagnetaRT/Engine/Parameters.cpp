#include "Parameters.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace MRT
{
namespace
{
int clampToWhole(const ParameterRange& range, int value)
{
    return (int) std::lround(range.clamp((float) value));
}
} // namespace

float ParameterRange::clamp(float value) const
{
    if (!std::isfinite(value))
        return defaultValue;

    return std::clamp(value, minimum, maximum);
}

float ParameterRange::toNormalised(float value) const
{
    if (maximum <= minimum)
        return 0.f;

    return (clamp(value) - minimum) / (maximum - minimum);
}

float ParameterRange::fromNormalised(float normalised) const
{
    const auto proportion = std::clamp(normalised, 0.f, 1.f);
    return minimum + proportion * (maximum - minimum);
}

Sampling clamped(const Sampling& sampling)
{
    auto result = Sampling {};

    result.temperature = temperatureRange.clamp(sampling.temperature);
    result.topK = clampToWhole(topKRange, sampling.topK);
    result.guidance = guidanceRange.clamp(sampling.guidance);
    result.noteGuidance = noteGuidanceRange.clamp(sampling.noteGuidance);
    result.drumGuidance = drumGuidanceRange.clamp(sampling.drumGuidance);

    return result;
}

Prompts makeSinglePrompt(const std::string& text)
{
    auto prompts = Prompts {};

    prompts[0].text = text;
    prompts[0].weight = 1.f;

    return prompts;
}

PromptWeights getWeights(const Prompts& prompts)
{
    auto weights = PromptWeights {};

    for (auto i = 0; i < maxPrompts; ++i)
        weights[(size_t) i] = prompts[(size_t) i].weight;

    return weights;
}

PromptWeights clamped(const PromptWeights& weights)
{
    auto result = PromptWeights {};

    for (auto i = 0u; i < weights.size(); ++i)
        result[i] = promptWeightRange.clamp(weights[i]);

    return result;
}

Generation clamped(const Generation& generation)
{
    auto result = generation;

    result.unmaskWidth = clampToWhole(unmaskWidthRange, generation.unmaskWidth);
    result.seedRotation = clampToWhole(seedRotationRange, generation.seedRotation);

    if (result.onsetMode != OnsetMode::Unmask)
        result.onsetMode = OnsetMode::Mask;

    return result;
}

Playback clamped(const Playback& playback)
{
    auto result = playback;

    result.volumeDecibels = volumeRange.clamp(playback.volumeDecibels);

    auto nearest = bufferSizeChoices.front();

    for (auto choice: bufferSizeChoices)
        if (std::abs(choice - playback.bufferSamples)
            < std::abs(nearest - playback.bufferSamples))
            nearest = choice;

    result.bufferSamples = nearest;

    return result;
}
} // namespace MRT
