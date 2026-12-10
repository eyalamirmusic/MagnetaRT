#pragma once

#include "Parameters.h"

#include <cstdint>
#include <string>

namespace MRT
{
// Where the style embedding for the current prompt is: none asked for, being
// encoded on the backend's worker, in use, or the encoder refused it.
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

    // Samples per channel waiting for the audio thread, and how many fit.
    int bufferedSamples = 0;
    int bufferCapacity = 0;

    // Blocks the audio thread asked for and the generator had not made yet.
    std::uint64_t underruns = 0;
};

struct LoadResult
{
    bool ok = false;
    std::string error;
};

// A real-time music generator, whatever runs it.
//
// Three threads touch one. The controller thread (the UI) loads, starts, stops
// and unloads; those calls block and are serialized by the caller. Parameter
// setters are safe from any thread. render() is the audio thread's only call,
// and it never locks or allocates: the backend generates ahead into a
// lock-free buffer and render() only copies out of it.
//
// start() before the audio stream opens and stop() after it closes. A backend
// resets its buffer on start, and that is only safe with no reader.
class Engine
{
public:
    virtual ~Engine() = default;

    // For a status line: "Magenta RealTime (MLX)", "silent".
    virtual std::string getName() const = 0;

    // Controller thread. Blocking — a model is hundreds of MB to map and a
    // style model to bring up — so an app runs it off the UI thread. Leaves the
    // engine loaded and stopped, with the prompt and sampling set before it
    // applied.
    virtual LoadResult load(const ModelPaths& paths) = 0;
    virtual void unload() = 0;
    virtual bool isLoaded() const = 0;

    // Controller thread. start() primes the buffer with a few frames, so it
    // blocks for roughly that long.
    virtual void start() = 0;
    virtual void stop() = 0;
    virtual bool isRunning() const = 0;

    // Any thread. Encoding a prompt is asynchronous; promptState() says where
    // it is. A prompt set before load() is applied by it.
    virtual void setPrompt(const std::string& text) = 0;
    virtual PromptState getPromptState() const = 0;

    // Any thread. Clamped to the ranges in Parameters.h.
    virtual void setSampling(const Sampling& sampling) = 0;
    virtual Sampling getSampling() const = 0;

    // Audio thread: `count` samples per channel at engineSampleRate. Always
    // writes all of them — silence where there was nothing — and returns false
    // when the generator fell behind.
    virtual bool render(float* left, float* right, int count) noexcept = 0;

    virtual EngineMetrics getMetrics() const = 0;
};
} // namespace MRT
