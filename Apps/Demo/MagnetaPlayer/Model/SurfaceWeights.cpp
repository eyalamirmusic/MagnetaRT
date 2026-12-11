// Ported from Magenta RealTime's MRT2 app (PromptSurface's weighting),
// Copyright Google LLC, Apache License 2.0. See ../NOTICE.

#include "SurfaceWeights.h"

#include <array>
#include <cmath>

namespace MagnetaPlayer
{
namespace
{
constexpr auto falloff = 2.f;
} // namespace

std::vector<float> calculateSurfaceWeights(SurfacePoint listener,
                                           const std::vector<SurfacePoint>& nodes)
{
    auto weights = std::vector<float>(nodes.size(), 0.f);

    if (nodes.empty())
        return weights;

    auto distances = std::vector<float>(nodes.size());

    for (auto i = 0u; i < nodes.size(); ++i)
        distances[i] = std::hypot(nodes[i].x - listener.x, nodes[i].y - listener.y);

    for (auto i = 0u; i < nodes.size(); ++i)
    {
        if (distances[i] < 1.f)
        {
            weights[i] = 1.f;
            return weights;
        }
    }

    auto sum = 0.f;

    for (auto i = 0u; i < nodes.size(); ++i)
    {
        weights[i] = 1.f / std::pow(distances[i], falloff);
        sum += weights[i];
    }

    for (auto& weight: weights)
        weight /= sum;

    return weights;
}

SurfacePoint defaultSurfacePosition(int index)
{
    static constexpr auto positions = std::array<SurfacePoint, 6> {{
        {0.2f, 0.2f},
        {0.8f, 0.2f},
        {0.5f, 0.8f},
        {0.5f, 0.5f},
        {0.5f, 0.5f},
        {0.5f, 0.5f},
    }};

    if (index < 0 || index >= (int) positions.size())
        return {0.5f, 0.5f};

    return positions[(size_t) index];
}
} // namespace MagnetaPlayer
