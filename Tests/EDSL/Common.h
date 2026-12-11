#pragma once

#include <MagnetaRT/EDSL/EDSL.h>

#include <eacp/GPU/CpuCompute/CpuCompute.h>
#include <eacp/GPU/GPU.h>

#include <NanoTest/NanoTest.h>

#include <cmath>
#include <random>
#include <span>

namespace MRT::EDSL
{
// The host-side plumbing every kernel test repeats: floats up, floats back,
// and a spread of inputs worth running a kernel over. The reference each test
// asserts against is scalar C++ in the test body, which is what makes the same
// assertion catch a divergence between MSL, HLSL, SPIR-V and the interpreter.
inline Vector<float> sized(int elementCount)
{
    auto values = Vector<float>();
    values.resize(elementCount);
    return values;
}

inline Vector<float> filledWith(int elementCount, float value)
{
    auto values = sized(elementCount);

    for (auto i = 0; i < elementCount; ++i)
        values[i] = value;

    return values;
}

inline bool hasDevice()
{
    return eacp::GPU::Device::shared().isValid();
}

inline eacp::GPU::Buffer storageOf(const Vector<float>& values)
{
    return eacp::GPU::Device::shared().makeBuffer(
        values.data(),
        (int) sizeof(float) * values.size(),
        eacp::GPU::BufferUsage::Storage);
}

inline eacp::GPU::Buffer outputFor(int elementCount)
{
    return eacp::GPU::Device::shared().makeBuffer((int) sizeof(float)
                                                  * elementCount);
}

inline Vector<float> readBack(const eacp::GPU::Buffer& buffer, int elementCount)
{
    auto values = sized(elementCount);
    buffer.read(values.data(), (int) sizeof(float) * elementCount);
    return values;
}

template <typename T>
std::span<T> spanOf(Vector<T>& values)
{
    return {values.data(), (std::size_t) values.size()};
}

template <typename T>
std::span<const T> spanOf(const Vector<T>& values)
{
    return {values.data(), (std::size_t) values.size()};
}

// Values in [-range, range], from a generator whose sequence the standard
// specifies rather than an implementation: the same numbers reach the device
// and the reference on every machine, so a disagreement is the kernel.
inline Vector<float> spreadValues(int count, unsigned seed, float range)
{
    auto engine = std::mt19937 {seed};
    auto values = sized(count);

    for (auto i = 0; i < count; ++i)
        values[i] = range * ((float) (engine() % 2001u) / 1000.f - 1.f);

    return values;
}

inline bool isClose(float actual, double expected, double tolerance)
{
    return std::abs((double) actual - expected)
           <= tolerance * (1.0 + std::abs(expected));
}
} // namespace MRT::EDSL
