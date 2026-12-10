#include <MagnetaRT/Engine/Parameters.h>
#include <NanoTest/NanoTest.h>

#include <cmath>
#include <limits>

using namespace nano;
using namespace MRT;

auto tDefaultsAreInsideTheirRanges = test("Parameters/defaultsInsideRanges") = []
{
    for (const auto& range: {temperatureRange, topKRange, guidanceRange})
    {
        check(range.defaultValue >= range.minimum);
        check(range.defaultValue <= range.maximum);
    }
};

auto tNormalisedRoundTrip = test("Parameters/normalisedRoundTrip") = []
{
    for (const auto& range: {temperatureRange, topKRange, guidanceRange})
    {
        check(range.toNormalised(range.minimum) == 0.f);
        check(range.toNormalised(range.maximum) == 1.f);

        const auto back = range.fromNormalised(range.toNormalised(range.defaultValue));
        check(std::abs(back - range.defaultValue) < 1e-4f);
    }
};

auto tClampedKeepsEveryFieldInRange = test("Parameters/clamped") = []
{
    const auto result = clamped({99.f, 5000, -20.f});

    check(result.temperature == temperatureRange.maximum);
    check(result.topK == (int) topKRange.maximum);
    check(result.guidance == guidanceRange.minimum);
};

auto tNonFiniteFallsBackToDefault = test("Parameters/nonFinite") = []
{
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    check(temperatureRange.clamp(nan) == temperatureRange.defaultValue);
};
