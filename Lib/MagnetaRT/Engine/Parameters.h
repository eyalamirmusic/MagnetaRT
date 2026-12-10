#pragma once

#include <string>

namespace MRT
{
// What every backend renders: 48 kHz stereo. Magenta RealTime generates 40 ms
// frames of 1920 samples at 25 Hz; the audio device asks for whatever block
// size it likes and the engine's ring buffer absorbs the difference.
inline constexpr int engineSampleRate = 48000;
inline constexpr int engineChannels = 2;

// A control's range and where it starts. The values match the bundled
// Magenta RealTime AUv3's parameters, so a setting here sounds the same there.
struct ParameterRange
{
    float minimum = 0.f;
    float maximum = 1.f;
    float defaultValue = 0.f;

    float clamp(float value) const;

    // To and from 0-1, which is what eacp's Slider speaks.
    float toNormalised(float value) const;
    float fromNormalised(float normalised) const;
};

inline constexpr auto temperatureRange = ParameterRange {0.f, 3.f, 1.3f};
inline constexpr auto topKRange = ParameterRange {1.f, 1024.f, 40.f};

// Classifier-free guidance on the style (MusicCoCa) embedding — "prompt
// adherence" in the AUv3. Below zero pushes away from the prompt.
inline constexpr auto guidanceRange = ParameterRange {-1.f, 7.f, 3.f};

struct Sampling
{
    float temperature = temperatureRange.defaultValue;
    int topK = (int) topKRange.defaultValue;
    float guidance = guidanceRange.defaultValue;

    bool operator==(const Sampling&) const = default;
};

// Every field inside its range, top-k rounded to a whole count.
Sampling clamped(const Sampling& sampling);

// Where a model lives on disk: the transformer and the style-model assets.
struct ModelPaths
{
    // An exported `.mlxfn`, or a directory holding one (and, beside it, the
    // `<name>_state.safetensors` the export writes).
    std::string model;

    // A directory with a `musiccoca/` subfolder of TFLite assets:
    // text_encoder.tflite, pretrained_vector_quantizer.tflite, spm.model and
    // the rest.
    std::string resources;
};
} // namespace MRT
