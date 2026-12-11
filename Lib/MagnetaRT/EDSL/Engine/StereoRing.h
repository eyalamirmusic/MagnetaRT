#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <vector>

namespace MRT::EDSL
{
// The handover between the inference thread writing whole frames and the
// audio thread reading device blocks: one producer, one consumer, stereo, no
// locks and no allocation after prepare().
//
// The indices only grow; a slot is index & mask. The producer publishes with a
// release store of writeIndex after the samples are in place, the consumer
// with a release store of readIndex after it has copied them out, and each
// side acquires the other's index, so neither ever sees a half-written slot.
class StereoRing
{
public:
    // Rounds up to a power of two. Not while either side runs.
    void prepare(int capacitySamples)
    {
        auto capacity = 1;

        while (capacity < capacitySamples)
            capacity *= 2;

        left.assign((size_t) capacity, 0.f);
        right.assign((size_t) capacity, 0.f);
        mask = (std::uint64_t) capacity - 1;
        reset();
    }

    // Empty again. Not while either side runs.
    void reset()
    {
        writeIndex.store(0, std::memory_order_relaxed);
        readIndex.store(0, std::memory_order_relaxed);
    }

    int capacity() const { return (int) left.size(); }

    // Either side; a snapshot.
    int available() const
    {
        return (int) (writeIndex.load(std::memory_order_acquire)
                      - readIndex.load(std::memory_order_acquire));
    }

    // Producer. Writes all `count` samples or nothing.
    bool write(const float* leftIn, const float* rightIn, int count)
    {
        auto write = writeIndex.load(std::memory_order_relaxed);
        auto read = readIndex.load(std::memory_order_acquire);

        if ((std::uint64_t) capacity() - (write - read) < (std::uint64_t) count)
            return false;

        for (auto i = 0; i < count; ++i)
        {
            auto slot = (write + (std::uint64_t) i) & mask;
            left[slot] = leftIn[i];
            right[slot] = rightIn[i];
        }

        writeIndex.store(write + (std::uint64_t) count, std::memory_order_release);
        return true;
    }

    // Producer, interleaved L R L R input.
    bool writeInterleaved(const float* samples, int count)
    {
        auto write = writeIndex.load(std::memory_order_relaxed);
        auto read = readIndex.load(std::memory_order_acquire);

        if ((std::uint64_t) capacity() - (write - read) < (std::uint64_t) count)
            return false;

        for (auto i = 0; i < count; ++i)
        {
            auto slot = (write + (std::uint64_t) i) & mask;
            left[slot] = samples[2 * i];
            right[slot] = samples[2 * i + 1];
        }

        writeIndex.store(write + (std::uint64_t) count, std::memory_order_release);
        return true;
    }

    // Consumer. Copies out up to `count` samples and returns how many.
    int read(float* leftOut, float* rightOut, int count) noexcept
    {
        auto read = readIndex.load(std::memory_order_relaxed);
        auto write = writeIndex.load(std::memory_order_acquire);
        auto ready = (int) std::min<std::uint64_t>(write - read, (std::uint64_t) count);

        for (auto i = 0; i < ready; ++i)
        {
            auto slot = (read + (std::uint64_t) i) & mask;
            leftOut[i] = left[slot];
            rightOut[i] = right[slot];
        }

        readIndex.store(read + (std::uint64_t) ready, std::memory_order_release);
        return ready;
    }

private:
    std::vector<float> left, right;
    std::uint64_t mask = 0;

    alignas(64) std::atomic<std::uint64_t> writeIndex {0};
    alignas(64) std::atomic<std::uint64_t> readIndex {0};
};
} // namespace MRT::EDSL
