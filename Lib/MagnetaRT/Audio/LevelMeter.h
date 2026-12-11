#pragma once

#include <atomic>

namespace MRT
{
// Linear levels (1 = full scale) of the two channels, for a meter.
struct StereoLevels
{
    // The highest absolute sample since the last readLevels().
    float peakLeft = 0.f;
    float peakRight = 0.f;

    // Root mean square, smoothed over about LevelMeter::rmsSeconds.
    float rmsLeft = 0.f;
    float rmsRight = 0.f;
};

// Stereo peak and RMS, measured on the audio thread and read on another.
//
// One writer, the audio thread, in process(): no locks, no allocation. Any
// thread may call readLevels(), which takes the peaks since the previous call
// (a compare-and-swap with the writer, so none is lost) and the current RMS.
// Meant for one reader, the UI's timer: two readers would share the peaks.
class LevelMeter
{
public:
    static constexpr float rmsSeconds = 0.3f;

    // Audio thread.
    void process(const float* left, const float* right, int count, int sampleRate) noexcept;

    // Any thread.
    StereoLevels readLevels() noexcept;

    // Any thread: everything back to silence.
    void clear() noexcept;

private:
    std::atomic<float> peakLeft {0.f};
    std::atomic<float> peakRight {0.f};
    std::atomic<float> rmsLeft {0.f};
    std::atomic<float> rmsRight {0.f};

    // The smoothed mean squares; audio thread only.
    float meanSquareLeft = 0.f;
    float meanSquareRight = 0.f;
    std::atomic<bool> clearRequested {false};
};
} // namespace MRT
