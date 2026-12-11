#pragma once

#include <vector>

namespace MagnetaPlayer
{
struct SurfacePoint
{
    float x = 0.f;
    float y = 0.f;
};

// The MRT2 surface's blend: inverse-distance weighting with a falloff of 2,
// normalised to sum to 1, from the listener to every prompt node (upstream's
// calculateWeights in PromptSurface.tsx). Distances are in pixels; a node
// within one pixel of the listener takes all the weight.
std::vector<float> calculateSurfaceWeights(SurfacePoint listener,
                                           const std::vector<SurfacePoint>& nodes);

// Where the first six nodes start on a fresh surface, normalised with y up,
// and the listener's start (upstream's DEFAULT_SURFACE_POSITIONS).
SurfacePoint defaultSurfacePosition(int index);
inline constexpr SurfacePoint defaultListenerPosition {0.5f, 0.5f};
} // namespace MagnetaPlayer
