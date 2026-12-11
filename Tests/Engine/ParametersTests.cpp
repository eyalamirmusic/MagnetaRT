#include <MagnetaRT/Engine/Parameters.h>
#include <NanoTest/NanoTest.h>

#include <cmath>
#include <limits>

using namespace nano;
using namespace MRT;

namespace
{
constexpr ParameterRange allRanges[] = {temperatureRange,
                                        topKRange,
                                        guidanceRange,
                                        noteGuidanceRange,
                                        drumGuidanceRange,
                                        promptWeightRange,
                                        unmaskWidthRange,
                                        seedRotationRange,
                                        volumeRange};
} // namespace

auto tDefaultsAreInsideTheirRanges = test("Parameters/defaultsInsideRanges") = []
{
    for (const auto& range: allRanges)
    {
        check(range.defaultValue >= range.minimum);
        check(range.defaultValue <= range.maximum);
    }
};

// Upstream's MRT2 app (examples/common/react_ui/constants.ts).
auto tDefaultsMatchTheMrt2App = test("Parameters/defaultsMatchMrt2") = []
{
    const auto sampling = Sampling {};

    check(sampling.temperature == 1.1f);
    check(sampling.topK == 50);
    check(sampling.guidance == 1.6f);
    check(sampling.noteGuidance == 2.4f);
    check(sampling.drumGuidance == 4.f);

    const auto generation = Generation {};
    check(generation.unmaskWidth == 0);
    check(!generation.drumless);
    check(generation.onsetMode == OnsetMode::Mask);
    check(generation.seedRotation == 0);

    const auto playback = Playback {};
    check(playback.volumeDecibels == 0.f);
    check(!playback.mute && !playback.midiGate);
    check(playback.bufferSamples == defaultBufferSamples);
};

auto tNormalisedRoundTrip = test("Parameters/normalisedRoundTrip") = []
{
    for (const auto& range: allRanges)
    {
        check(range.toNormalised(range.minimum) == 0.f);
        check(range.toNormalised(range.maximum) == 1.f);

        const auto back = range.fromNormalised(range.toNormalised(range.defaultValue));
        check(std::abs(back - range.defaultValue) < 1e-4f);
    }
};

auto tClampedKeepsEveryFieldInRange = test("Parameters/clamped") = []
{
    const auto result = clamped(Sampling {99.f, 5000, -20.f, 40.f, -3.f});

    check(result.temperature == temperatureRange.maximum);
    check(result.topK == (int) topKRange.maximum);
    check(result.guidance == guidanceRange.minimum);
    check(result.noteGuidance == noteGuidanceRange.maximum);
    check(result.drumGuidance == drumGuidanceRange.minimum);
};

auto tNonFiniteFallsBackToDefault = test("Parameters/nonFinite") = []
{
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    check(temperatureRange.clamp(nan) == temperatureRange.defaultValue);
};

auto tGenerationIsClamped = test("Parameters/clampedGeneration") = []
{
    auto generation = Generation {};
    generation.unmaskWidth = 500;
    generation.seedRotation = -4;
    generation.onsetMode = (OnsetMode) 7;

    const auto result = clamped(generation);
    check(result.unmaskWidth == unmaskWidthSolo);
    check(result.seedRotation == 0);
    check(result.onsetMode == OnsetMode::Mask);
};

auto tPlaybackSnapsTheBuffer = test("Parameters/clampedPlayback") = []
{
    auto playback = Playback {};
    playback.volumeDecibels = -100.f;
    playback.bufferSamples = 5000;

    auto result = clamped(playback);
    check(result.volumeDecibels == volumeRange.minimum);
    check(result.bufferSamples == 4096);

    playback.bufferSamples = 100;
    check(clamped(playback).bufferSamples == 2048);

    playback.bufferSamples = 100000;
    check(clamped(playback).bufferSamples == 8192);
};

auto tPrompts = test("Parameters/prompts") = []
{
    const auto prompts = makeSinglePrompt("lofi piano");

    check(prompts[0].text == "lofi piano" && prompts[0].weight == 1.f);
    check(prompts[0].kind == PromptKind::Text && prompts[0].isActive());

    for (auto i = 1; i < maxPrompts; ++i)
        check(!prompts[(size_t) i].isActive());

    const auto weights = getWeights(prompts);
    check(weights[0] == 1.f && weights[1] == 0.f);

    const auto limited = clamped(PromptWeights {2.f, -1.f, 0.5f, 0.f, 0.f, 0.f});
    check(limited[0] == 1.f && limited[1] == 0.f && limited[2] == 0.5f);
};
