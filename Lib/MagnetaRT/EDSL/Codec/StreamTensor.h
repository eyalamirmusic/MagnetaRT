#pragma once

#include "Conv2d.h"

#include <cstdint>
#include <memory>

namespace MRT::EDSL
{
// The buffers SpectroStream's streaming convolutions read and write, shared by
// the decoder and the encoder.

inline constexpr std::int64_t floatBytes = 4;

inline std::unique_ptr<eacp::GPU::Buffer> zeroBuffer(eacp::GPU::Device& device,
                                                     std::int64_t floats)
{
    auto zeros = Vector<float>();
    zeros.resize((int) floats, 0.f);

    return std::make_unique<eacp::GPU::Buffer>(device.makeBuffer(
        zeros.data(), floats * floatBytes, eacp::GPU::BufferUsage::Storage));
}

// An activation a time kernel reads with its history in front:
// [batch][history + frames][freq][channels], twice, the buffers swapping each
// call.
struct StreamTensor
{
    using Buffer = eacp::GPU::Buffer;
    using BufferRange = eacp::GPU::BufferRange;

    int batch = 1;
    int history = 0;
    int frames = 1;
    int freq = 1;
    int channels = 1;
    std::unique_ptr<Buffer> buffers[2];

    StreamTensor() = default;

    StreamTensor(eacp::GPU::Device& device, int b, int h, int t, int f, int c)
        : batch(b)
        , history(h)
        , frames(t)
        , freq(f)
        , channels(c)
    {
        buffers[0] = zeroBuffer(device, count());
        buffers[1] = zeroBuffer(device, count());
    }

    int time() const { return history + frames; }
    int pixels() const { return freq * channels; }
    int batchStride() const { return time() * pixels(); }
    std::int64_t count() const { return (std::int64_t) batch * batchStride(); }

    BufferRange from(int parity, std::int64_t firstFloat) const
    {
        return {buffers[parity].get(),
                firstFloat * floatBytes,
                (count() - firstFloat) * floatBytes};
    }

    BufferRange whole(int parity) const { return from(parity, 0); }

    // Where this call's frames go, batch 0's; batch b is batchStride() on.
    BufferRange fresh(int parity) const
    {
        return from(parity, (std::int64_t) history * pixels());
    }

    // The last `history` frames, which the next call reads first.
    BufferRange tail(int parity) const
    {
        return from(parity, (std::int64_t) frames * pixels());
    }

    ActivationStrides strides() const { return {batchStride(), channels}; }

    void clear()
    {
        auto zeros = Vector<float>();
        zeros.resize((int) count(), 0.f);

        for (auto& buffer: buffers)
            buffer->update(zeros.data(), count() * floatBytes);
    }
};

struct ConvWeights
{
    eacp::GPU::BufferRange weight;
    eacp::GPU::BufferRange bias;
};
} // namespace MRT::EDSL
