#include "Parameters.h"

#include <algorithm>
#include <cmath>

namespace MRT
{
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
    result.topK = (int) std::lround(topKRange.clamp((float) sampling.topK));
    result.guidance = guidanceRange.clamp(sampling.guidance);

    return result;
}
} // namespace MRT
