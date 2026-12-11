#include <MagnetaRT/Audio/LevelMeter.h>
#include <MagnetaRT/Engine/Parameters.h>
#include <NanoTest/NanoTest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>
#include <vector>

using namespace nano;
using namespace MRT;

namespace
{
bool near(float a, float b, float tolerance = 1e-3f)
{
    return std::abs(a - b) < tolerance;
}
} // namespace

auto tSilenceReadsZero = test("LevelMeter/silence") = []
{
    auto meter = LevelMeter {};
    const auto levels = meter.readLevels();

    check(levels.peakLeft == 0.f && levels.peakRight == 0.f);
    check(levels.rmsLeft == 0.f && levels.rmsRight == 0.f);
};

// Peaks are the highest since the last read, per channel, and a read takes
// them.
auto tPeaksHoldUntilRead = test("LevelMeter/peaks") = []
{
    auto meter = LevelMeter {};
    auto left = std::vector<float>(256, 0.f);
    auto right = std::vector<float>(256, 0.f);

    left[10] = -0.8f;
    right[20] = 0.3f;
    meter.process(left.data(), right.data(), 256, engineSampleRate);

    left[10] = 0.1f;
    right[20] = 0.f;
    meter.process(left.data(), right.data(), 256, engineSampleRate);

    auto levels = meter.readLevels();
    check(near(levels.peakLeft, 0.8f));
    check(near(levels.peakRight, 0.3f));

    levels = meter.readLevels();
    check(levels.peakLeft == 0.f && levels.peakRight == 0.f, "taken by the read");
};

// A steady sine settles at amplitude / sqrt(2), whatever the block size.
auto tRmsSettles = test("LevelMeter/rms") = []
{
    for (auto block: {64, 512, 2048})
    {
        auto meter = LevelMeter {};
        auto left = std::vector<float>((size_t) block);
        auto right = std::vector<float>((size_t) block, 0.f);
        auto phase = 0.0;

        // Three seconds: ten time constants.
        for (auto done = 0; done < 3 * engineSampleRate; done += block)
        {
            for (auto& sample: left)
            {
                sample = 0.5f * (float) std::sin(phase);
                phase += 2.0 * 3.14159265358979 * 440.0 / engineSampleRate;
            }

            meter.process(left.data(), right.data(), block, engineSampleRate);
        }

        const auto levels = meter.readLevels();
        check(near(levels.rmsLeft, 0.5f / std::sqrt(2.f), 0.01f));
        check(levels.rmsRight == 0.f);
    }
};

auto tClearAndBadInput = test("LevelMeter/clearAndBadInput") = []
{
    auto meter = LevelMeter {};
    auto ones = std::vector<float>(4800, 1.f);

    meter.process(ones.data(), ones.data(), 4800, engineSampleRate);
    check(meter.readLevels().rmsLeft > 0.f);

    meter.clear();
    check(meter.readLevels().rmsLeft == 0.f);

    auto bad = std::vector<float>(64, std::nanf(""));
    meter.process(bad.data(), bad.data(), 64, engineSampleRate);
    meter.process(ones.data(), ones.data(), 0, engineSampleRate);

    const auto levels = meter.readLevels();
    check(std::isfinite(levels.rmsLeft) && std::isfinite(levels.peakLeft));
};

// One writer, one reader, concurrently: every peak written is seen exactly
// once across the reads, none lost to the reset.
auto tConcurrentReads = test("LevelMeter/concurrentReads") = []
{
    auto meter = LevelMeter {};
    auto done = std::atomic<bool> {false};
    auto highest = 0.f;

    auto reader = std::thread {[&]
                               {
                                   while (!done)
                                       highest = std::max(highest, meter.readLevels().peakLeft);
                               }};

    auto block = std::vector<float>(128, 0.f);

    for (auto i = 1; i <= 2000; ++i)
    {
        block[0] = (float) i / 2000.f;
        meter.process(block.data(), block.data(), 128, engineSampleRate);
    }

    done = true;
    reader.join();

    highest = std::max(highest, meter.readLevels().peakLeft);
    check(highest == 1.f);
};
