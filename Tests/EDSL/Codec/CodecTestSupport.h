#pragma once

#include "../Common.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

namespace MRT::EDSL::CodecTests
{
inline eacp::GPU::Buffer uintStorageOf(const Vector<std::uint32_t>& values)
{
    return eacp::GPU::Device::shared().makeBuffer(
        values.data(),
        (std::int64_t) sizeof(std::uint32_t) * values.size(),
        eacp::GPU::BufferUsage::Storage);
}

inline Vector<double> zeroesDouble(int count)
{
    auto values = Vector<double>();
    values.resize(count);

    for (auto i = 0; i < count; ++i)
        values[i] = 0.0;

    return values;
}

inline double eluReference(double x)
{
    return x > 0.0 ? x : std::exp(x) - 1.0;
}

// Every element within tolerance * (1 + |expected|) — absolute near zero,
// relative above one — and, when not, where the worst one was, so a failure
// names the element rather than a count.
inline bool allClose(const Vector<float>& actual,
                     const Vector<double>& expected,
                     double tolerance,
                     const std::string& label)
{
    if (actual.size() != expected.size())
    {
        std::printf("    %s: %d values, expected %d\n",
                    label.c_str(),
                    (int) actual.size(),
                    (int) expected.size());
        return false;
    }

    auto worst = 0.0;
    auto worstAt = -1;
    auto failures = 0;

    for (auto i = 0; i < expected.size(); ++i)
    {
        auto error = std::abs((double) actual[i] - expected[i])
                     / (1.0 + std::abs(expected[i]));

        if (!(error <= tolerance))
            ++failures;

        if (!(error <= worst))
        {
            worst = error;
            worstAt = i;
        }
    }

    if (failures > 0)
        std::printf("    %s: %d of %d outside %.1e, worst %.3e at %d (%f vs %f)\n",
                    label.c_str(),
                    failures,
                    (int) expected.size(),
                    tolerance,
                    worst,
                    worstAt,
                    worstAt >= 0 ? actual[worstAt] : 0.f,
                    worstAt >= 0 ? expected[worstAt] : 0.0);

    return failures == 0;
}

inline bool exactlyEqual(const Vector<float>& actual, const Vector<float>& expected)
{
    if (actual.size() != expected.size())
        return false;

    for (auto i = 0; i < expected.size(); ++i)
        if (actual[i] != expected[i])
            return false;

    return true;
}
} // namespace MRT::EDSL::CodecTests
