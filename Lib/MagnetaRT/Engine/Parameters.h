#pragma once

#include <array>
#include <string>

namespace MRT
{
// What every backend renders: 48 kHz stereo. Magenta RealTime generates 40 ms
// frames of 1920 samples at 25 Hz; the audio device asks for whatever block
// size it likes and the engine's ring buffer absorbs the difference.
inline constexpr int engineSampleRate = 48000;
inline constexpr int engineChannels = 2;
inline constexpr int engineFrameSamples = 1920;

// A control's range and where it starts. The values match upstream's MRT2
// app (examples/common/react_ui/constants.ts and the sliders of
// examples/mrt2/ui), so a setting here sounds the same there.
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

inline constexpr auto temperatureRange = ParameterRange {0.f, 3.f, 1.1f};
inline constexpr auto topKRange = ParameterRange {1.f, 1024.f, 50.f};

// Classifier-free guidance. "Style strength" on the MusicCoCa embedding,
// "note strength" on the MIDI notes and the drums token's guidance: 0-5 in
// the MRT2 app.
inline constexpr auto guidanceRange = ParameterRange {0.f, 5.f, 1.6f};
inline constexpr auto noteGuidanceRange = ParameterRange {0.f, 5.f, 2.4f};
inline constexpr auto drumGuidanceRange = ParameterRange {0.f, 5.f, 4.f};

struct Sampling
{
    float temperature = temperatureRange.defaultValue;
    int topK = (int) topKRange.defaultValue;

    // Style (MusicCoCa) guidance: "prompt adherence".
    float guidance = guidanceRange.defaultValue;
    float noteGuidance = noteGuidanceRange.defaultValue;
    float drumGuidance = drumGuidanceRange.defaultValue;

    bool operator==(const Sampling&) const = default;
};

// Every field inside its range, top-k rounded to a whole count.
Sampling clamped(const Sampling& sampling);

// ---------------------------------------------------------------------------
// Prompts

// The prompt slots a style is blended from: kMaxPrompts in magentart.
inline constexpr int maxPrompts = 6;

// A slot's weight. Raw, not normalised: the engine normalises the blend.
inline constexpr auto promptWeightRange = ParameterRange {0.f, 1.f, 0.f};

// Audio prompts are MusicCoCa's input: mono at 16 kHz, up to 10 s. A shorter
// clip is looped to the full 10 s, as the MRT2 app does.
inline constexpr int audioPromptSampleRate = 16000;
inline constexpr int audioPromptMaxSamples = 10 * audioPromptSampleRate;

enum class PromptKind
{
    // `text` is a MusicCoCa text prompt ("musiccoca:<12 ids>" is taken as the
    // style tokens directly, where the engine supports it).
    Text,

    // The slot's style comes from audio given to setAudioPrompt(); `text` is
    // only its display name.
    Audio
};

struct PromptSlot
{
    PromptKind kind = PromptKind::Text;
    std::string text;
    float weight = promptWeightRange.defaultValue;

    // Whether the slot contributes: it has text (or audio) and some weight.
    bool isActive() const { return !text.empty() && weight > 0.f; }

    bool operator==(const PromptSlot&) const = default;
};

using Prompts = std::array<PromptSlot, maxPrompts>;
using PromptWeights = std::array<float, maxPrompts>;

// One text prompt in the first slot at full weight, the rest empty: what
// Engine::setPrompt() sets.
Prompts makeSinglePrompt(const std::string& text);

PromptWeights getWeights(const Prompts& prompts);

// Every weight inside promptWeightRange.
PromptWeights clamped(const PromptWeights& weights);

// ---------------------------------------------------------------------------
// Generation: what the model is asked for beyond sampling.

// How a held MIDI note is written into the piano-roll conditioning.
enum class OnsetMode
{
    // On = 3 every frame (magentart's default).
    Mask = 0,

    // Onset = 2 on the first frame, continuation = 1 after.
    Unmask = 1
};

// Around each held note, how many pitches are unmasked (forced "off"), so
// the model plays only the notes given. 127 is the MRT2 app's "Solo".
inline constexpr auto unmaskWidthRange = ParameterRange {0.f, 127.f, 0.f};
inline constexpr int unmaskWidthSolo = 127;

// An offset to the sampler's seeds: a different take on the same settings.
inline constexpr auto seedRotationRange = ParameterRange {0.f, 1000.f, 0.f};

struct Generation
{
    int unmaskWidth = (int) unmaskWidthRange.defaultValue;

    // The drums token says "no drums" (the MRT2 app's "Filter Drums").
    bool drumless = false;

    OnsetMode onsetMode = OnsetMode::Mask;
    int seedRotation = (int) seedRotationRange.defaultValue;

    bool operator==(const Generation&) const = default;
};

Generation clamped(const Generation& generation);

// ---------------------------------------------------------------------------
// Playback: what happens to the audio between the model and render().

inline constexpr auto volumeRange = ParameterRange {-60.f, 12.f, 0.f};

// The ring buffer between the generator and render(), in samples per
// channel: the AUv3 / MRT2 choices. The default is 4096 rather than the
// apps' 2048: a frame is 1920, so a 2048 ring only has room for a new frame
// once 128 samples or fewer are left, and any device block over 128 finds it
// short about once a frame. 4096 is about 85 ms of latency.
inline constexpr std::array<int, 3> bufferSizeChoices {2048, 4096, 8192};
inline constexpr int defaultBufferSamples = 4096;

struct Playback
{
    float volumeDecibels = volumeRange.defaultValue;
    bool mute = false;

    // Silence while no MIDI note is held (an envelope, not a hard gate).
    bool midiGate = false;

    // One of bufferSizeChoices. A backend that cannot resize its ring keeps
    // its own size and reports it in getPlayback() and the metrics.
    int bufferSamples = defaultBufferSamples;

    bool operator==(const Playback&) const = default;
};

// Volume inside its range, the buffer size snapped to the nearest choice.
Playback clamped(const Playback& playback);

// MIDI note numbers the engine takes: 0-127.
inline constexpr int midiNoteCount = 128;

// The MRT2 app's silent prefill: 550 frames (22 s), enough to fill every
// layer's attention window so nothing earlier still shapes the output.
inline constexpr int defaultSilentPrefillFrames = 550;

// Audio prefill input: 48 kHz stereo, at most 28 s (the SpectroStream
// encoder's fixed input). The first and last second are trimmed: the codec
// frames RealtimeRunner::prefill_state drops at each end.
inline constexpr int prefillMaxSamples = 28 * engineSampleRate;
inline constexpr int prefillTrimFrames = 25;

// ---------------------------------------------------------------------------

// Where a model lives on disk: the transformer and the style-model assets.
struct ModelPaths
{
    // An exported `.mlxfn`, or a directory holding one (and, beside it, the
    // `<name>_state.safetensors` the export writes).
    std::string model;

    // A directory with a `musiccoca/` subfolder of TFLite assets:
    // text_encoder.tflite, pretrained_vector_quantizer.tflite, spm.model and
    // the rest. Its `spectrostream/spectrostream_encoder.mlxfn`, when there,
    // is what audio prefill encodes with.
    std::string resources;

    // The SpectroStream encoder for audio prefill. Empty: the model's folder
    // or resources/spectrostream, whichever has spectrostream_encoder.mlxfn.
    // Optional: without it, everything but audio prefill works.
    std::string prefillEncoder;
};
} // namespace MRT
