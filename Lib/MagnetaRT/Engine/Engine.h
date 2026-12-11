#pragma once

#include "Parameters.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace MRT
{
// Where a prompt's style embedding is: none asked for, being encoded on the
// backend's worker, in use, or the encoder refused it.
enum class PromptState
{
    None,
    Encoding,
    Ready,
    Failed
};

// What the generator is doing, for a status line. Filled by the backend from
// whatever it measures; zero where it measures nothing.
struct EngineMetrics
{
    // The last frame's wall time. Over 40 ms and a 25 Hz model cannot keep up.
    float frameMilliseconds = 0.f;

    // The language model's share of it, where the backend times it apart.
    float transformerMilliseconds = 0.f;

    // Samples per channel waiting for the audio thread, and how many fit.
    int bufferedSamples = 0;
    int bufferCapacity = 0;

    // Blocks the audio thread asked for and the generator had not made yet
    // ("dropped frames" in the MRT2 app), since load or resetUnderruns().
    std::uint64_t underruns = 0;
};

// What an engine can do, so a UI can grey out the rest. Everything an engine
// cannot do is still safe to call: it is ignored (a getter then returns what
// was last set, or the default).
struct Capabilities
{
    // Prompts. multiplePrompts: all six slots blend by weight; without it
    // only the heaviest active text slot plays. liveReweighting:
    // setPromptWeights() re-blends without encoding again. textPrompts: free
    // text is encoded (otherwise only "musiccoca:<ids>" works).
    bool textPrompts = false;
    bool multiplePrompts = false;
    bool liveReweighting = false;
    bool audioPrompts = false;
    bool perPromptState = false;

    // Sampling.
    bool temperature = false;
    bool topK = false;
    bool styleGuidance = false;
    bool noteGuidance = false;
    bool drumGuidance = false;

    // Notes and Generation.
    bool midiNotes = false;
    bool unmaskWidth = false;
    bool drumless = false;
    bool onsetMode = false;
    bool seedRotation = false;

    // Playback.
    bool volume = false; // volume and mute
    bool midiGate = false;
    bool bufferSize = false;

    // Context.
    bool reset = false;
    bool resetToFactory = false;
    bool contextSnapshots = false;
    bool silentPrefill = false;
    bool audioPrefill = false;

    // Metrics: frame time (frameMilliseconds) and underruns.
    bool frameMetrics = false;

    // Everything on: what NullEngine reports, and a convenience for a
    // backend that does nearly all of it.
    static Capabilities all();

    bool operator==(const Capabilities&) const = default;
};

struct Result
{
    bool ok = false;
    std::string error;
};

using LoadResult = Result;

// The model's context — its attention state, the last ~20 s of music it
// "remembers" — as opaque bytes. Only the engine (and model) that saved it
// can load it; loadContext() refuses anything else.
using ContextSnapshot = std::vector<std::uint8_t>;

// A real-time music generator, whatever runs it.
//
// Threads. Three touch one:
//
// - The controller thread (the UI, or a worker it starts) loads, starts,
//   stops and unloads, and makes the other blocking calls marked "controller
//   thread" (prefill, context, reset). They are serialized by the caller and
//   may take seconds, so an app runs the slow ones off the UI thread.
// - Setters and getters not marked otherwise are safe from any thread,
//   concurrently with everything, and are picked up by the next frame. A
//   setter called before load() is applied by it: prompts, sampling,
//   generation and playback settings belong to the user, not the model, and
//   outlive a reload.
// - render() is the audio thread's only call, and it never locks or
//   allocates: the backend generates ahead into a lock-free buffer and
//   render() only copies out of it. noteOn()/noteOff() are lock-free too, so
//   a MIDI or audio thread may call them.
//
// start() before the audio stream opens and stop() after it closes. A backend
// resets its buffer on start, and that is only safe with no reader.
class Engine
{
public:
    virtual ~Engine() = default;

    // For a status line: "Magenta RealTime (MLX)", "silent".
    virtual std::string getName() const = 0;

    // Any thread. May change with load() (an optional asset that did or did
    // not load), so a UI asks again after one.
    virtual Capabilities getCapabilities() const = 0;

    // ---- Lifecycle (controller thread) -----------------------------------

    // Blocking — a model is hundreds of MB to map and a style model to bring
    // up. Leaves the engine loaded and stopped, with everything set before it
    // applied.
    virtual LoadResult load(const ModelPaths& paths) = 0;
    virtual void unload() = 0;
    virtual bool isLoaded() const = 0;

    // start() primes the buffer with a few frames, so it blocks for roughly
    // that long. It starts from the reset target (see reset()).
    virtual void start() = 0;
    virtual void stop() = 0;
    virtual bool isRunning() const = 0;

    // ---- Prompts ----------------------------------------------------------

    // All six slots: kinds, texts and raw weights. Text slots whose text
    // changed are encoded again, asynchronously (getPromptState says where
    // that is); the weights apply at once. The previous style plays on until
    // the new one is ready. With no slot holding text or audio, the current
    // style is kept.
    virtual void setPrompts(const Prompts& prompts) = 0;
    virtual Prompts getPrompts() const = 0;

    // Live re-weighting: the same prompts, new raw weights, no encoding.
    virtual void setPromptWeights(const PromptWeights& weights) = 0;

    // Makes `slot` an audio prompt: `count` mono samples at
    // audioPromptSampleRate (at most audioPromptMaxSamples; a shorter clip
    // is looped to fill them), encoded asynchronously. `name` is what
    // getPrompts() shows as its text. Null or empty samples clear the slot's
    // audio and turn it back into an (empty) text slot. The samples are
    // copied before it returns. A backend may block here until an encode in
    // flight has finished (Magenta does, up to a few seconds), so call it
    // from the controller thread.
    virtual void setAudioPrompt(int slot,
                                const std::string& name,
                                const float* samples,
                                int count) = 0;
    void clearAudioPrompt(int slot) { setAudioPrompt(slot, {}, nullptr, 0); }

    // None for an empty or out-of-range slot.
    virtual PromptState getPromptState(int slot) const = 0;

    // One text prompt in slot 0 at full weight (makeSinglePrompt). Kept for
    // the single-prompt callers; a backend may override it.
    virtual void setPrompt(const std::string& text);

    // The prompts in use, together: Failed if any failed, else Encoding if
    // any is encoding, else Ready if any is ready, else None.
    virtual PromptState getPromptState() const;

    // ---- Sampling, generation, notes --------------------------------------

    // Clamped to the ranges in Parameters.h.
    virtual void setSampling(const Sampling& sampling) = 0;
    virtual Sampling getSampling() const = 0;

    virtual void setGeneration(const Generation& generation) = 0;
    virtual Generation getGeneration() const = 0;

    // Any thread, lock-free. Notes outside 0-127 are ignored.
    virtual void noteOn(int note) noexcept = 0;
    virtual void noteOff(int note) noexcept = 0;
    void allNotesOff() noexcept;

    // ---- Playback ---------------------------------------------------------

    // Volume, mute and the MIDI gate apply in render(), smoothed. A new
    // bufferSamples applies at the next start().
    virtual void setPlayback(const Playback& playback) = 0;
    virtual Playback getPlayback() const = 0;

    // ---- Context (controller thread unless noted) -------------------------

    // Back to the reset target with a short fade in: the model's factory
    // state, or the last prefill or loaded context. Any thread: while
    // running, the generator does it at its next frame.
    virtual void reset() = 0;

    // Make the factory state the reset target again (undoing prefills and
    // loaded contexts) and go back to it.
    virtual void resetToFactory() = 0;

    // The live context, or nothing when there is no model or the backend
    // cannot. A running engine pauses generation for the copy.
    virtual std::optional<ContextSnapshot> saveContext() = 0;

    // Make `snapshot` the reset target; a running engine continues from it
    // at once, a stopped one at the next start().
    virtual Result loadContext(const ContextSnapshot& snapshot) = 0;

    // Fill the context with `frames` of silence and make that the reset
    // target: nothing heard before shapes what comes next. Blocks for
    // seconds. A running engine carries on from it; a stopped one stays
    // stopped.
    virtual Result prefillSilence(int frames = defaultSilentPrefillFrames) = 0;

    // Fill the context from music: `frames` interleaved stereo frames at
    // engineSampleRate, at most prefillMaxSamples (the rest is ignored), and
    // make that the reset target. Needs a few seconds more than the 2 s
    // trimmed. Blocks for seconds; running or stopped as prefillSilence().
    virtual Result prefillAudio(const float* interleavedStereo, int frames) = 0;

    // ---- Audio and metrics ------------------------------------------------

    // Audio thread: `count` samples per channel at engineSampleRate. Always
    // writes all of them — silence where there was nothing — and returns false
    // when the generator fell behind.
    virtual bool render(float* left, float* right, int count) noexcept = 0;

    virtual EngineMetrics getMetrics() const = 0;

    // Zero EngineMetrics::underruns.
    virtual void resetUnderruns() = 0;
};
} // namespace MRT
