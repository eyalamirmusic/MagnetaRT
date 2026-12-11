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
//
// Two things on top, both magentart's RingBuffer's:
//
// - A capacity below the allocation (setCapacity), the latency setting: the
//   producer only fills up to it. The allocation is twice the largest
//   capacity asked for, which is what makes discard() safe (below).
// - discard(): the producer drops everything not yet read, with the reader
//   running — what a reset does instead of magentart's racy ring reset. It
//   publishes a flush index; the consumer skips to it at its next read, and
//   the producer counts the skipped samples as free at once. Since the
//   producer never has more than `capacity` samples past the flush index, and
//   the allocation is twice that, it never writes a slot the consumer may
//   still be copying from the old side of it.
class StereoRing
{
public:
    // Allocates for capacities up to maxCapacity, and sets that capacity. Not
    // while either side runs.
    void prepare(int maxCapacity)
    {
        auto size = 1;

        while (size < 2 * maxCapacity)
            size *= 2;

        left.assign((size_t) size, 0.f);
        right.assign((size_t) size, 0.f);
        mask = (std::uint64_t) size - 1;
        limit = maxCapacity;
        setCapacity(maxCapacity);
        reset();
    }

    // Empty again. Not while either side runs.
    void reset()
    {
        writeIndex.store(0, std::memory_order_relaxed);
        readIndex.store(0, std::memory_order_relaxed);
        flushIndex.store(0, std::memory_order_relaxed);
    }

    // At most prepare()'s maxCapacity. Not while either side runs.
    void setCapacity(int samples)
    {
        usable.store(std::clamp(samples, 1, limit), std::memory_order_relaxed);
    }

    // Any thread.
    int capacity() const { return usable.load(std::memory_order_relaxed); }

    // Either side; a snapshot of what the consumer can still read.
    int available() const
    {
        const auto write = writeIndex.load(std::memory_order_acquire);
        const auto read = std::max(readIndex.load(std::memory_order_acquire),
                                   flushIndex.load(std::memory_order_acquire));
        return (int) (write - std::min(read, write));
    }

    // Producer: room for this many more samples.
    int freeSpace() const { return std::max(0, capacity() - available()); }

    // Producer. Writes all `count` samples or nothing.
    bool write(const float* leftIn, const float* rightIn, int count)
    {
        if (freeSpace() < count)
            return false;

        const auto write = writeIndex.load(std::memory_order_relaxed);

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
        if (freeSpace() < count)
            return false;

        const auto write = writeIndex.load(std::memory_order_relaxed);

        for (auto i = 0; i < count; ++i)
        {
            auto slot = (write + (std::uint64_t) i) & mask;
            left[slot] = samples[2 * i];
            right[slot] = samples[2 * i + 1];
        }

        writeIndex.store(write + (std::uint64_t) count, std::memory_order_release);
        return true;
    }

    // Producer: everything written and not yet read is dropped.
    void discard()
    {
        flushIndex.store(writeIndex.load(std::memory_order_relaxed), std::memory_order_release);
    }

    // Consumer. Copies out up to `count` samples and returns how many.
    int read(float* leftOut, float* rightOut, int count) noexcept
    {
        auto read = readIndex.load(std::memory_order_relaxed);
        const auto flush = flushIndex.load(std::memory_order_acquire);
        const auto write = writeIndex.load(std::memory_order_acquire);

        read = std::max(read, std::min(flush, write));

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
    int limit = 0;
    std::atomic<int> usable {0};

    alignas(64) std::atomic<std::uint64_t> writeIndex {0};
    alignas(64) std::atomic<std::uint64_t> readIndex {0};
    alignas(64) std::atomic<std::uint64_t> flushIndex {0};
};
} // namespace MRT::EDSL
