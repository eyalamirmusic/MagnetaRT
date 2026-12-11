#include "LevelMeter.h"

#include <algorithm>
#include <cmath>

namespace MRT
{
namespace
{
void raiseTo(std::atomic<float>& peak, float value) noexcept
{
    auto current = peak.load(std::memory_order_relaxed);

    while (current < value
           && !peak.compare_exchange_weak(current, value, std::memory_order_relaxed))
    {
    }
}

struct BlockLevels
{
    float peak = 0.f;
    float meanSquare = 0.f;
};

BlockLevels measure(const float* samples, int count) noexcept
{
    auto result = BlockLevels {};
    auto sum = 0.f;

    for (auto i = 0; i < count; ++i)
    {
        const auto sample = samples[i];
        result.peak = std::max(result.peak, std::abs(sample));
        sum += sample * sample;
    }

    result.meanSquare = sum / (float) count;

    // NaN or infinity from a misbehaving backend should not stick in a meter.
    if (!std::isfinite(result.peak) || !std::isfinite(result.meanSquare))
        return {};

    return result;
}
} // namespace

void LevelMeter::process(const float* left,
                         const float* right,
                         int count,
                         int sampleRate) noexcept
{
    if (clearRequested.exchange(false, std::memory_order_acquire))
    {
        meanSquareLeft = 0.f;
        meanSquareRight = 0.f;
    }

    if (count <= 0 || sampleRate <= 0)
        return;

    const auto leftLevels = measure(left, count);
    const auto rightLevels = measure(right, count);

    raiseTo(peakLeft, leftLevels.peak);
    raiseTo(peakRight, rightLevels.peak);

    // A one-pole on the block's mean square, so the time constant holds
    // whatever the block size.
    const auto alpha =
        1.f - std::exp(-(float) count / (rmsSeconds * (float) sampleRate));

    meanSquareLeft += alpha * (leftLevels.meanSquare - meanSquareLeft);
    meanSquareRight += alpha * (rightLevels.meanSquare - meanSquareRight);

    rmsLeft.store(std::sqrt(meanSquareLeft), std::memory_order_relaxed);
    rmsRight.store(std::sqrt(meanSquareRight), std::memory_order_relaxed);
}

StereoLevels LevelMeter::readLevels() noexcept
{
    auto levels = StereoLevels {};

    levels.peakLeft = peakLeft.exchange(0.f, std::memory_order_relaxed);
    levels.peakRight = peakRight.exchange(0.f, std::memory_order_relaxed);
    levels.rmsLeft = rmsLeft.load(std::memory_order_relaxed);
    levels.rmsRight = rmsRight.load(std::memory_order_relaxed);

    return levels;
}

void LevelMeter::clear() noexcept
{
    peakLeft.store(0.f, std::memory_order_relaxed);
    peakRight.store(0.f, std::memory_order_relaxed);
    rmsLeft.store(0.f, std::memory_order_relaxed);
    rmsRight.store(0.f, std::memory_order_relaxed);
    clearRequested.store(true, std::memory_order_release);
}
} // namespace MRT
