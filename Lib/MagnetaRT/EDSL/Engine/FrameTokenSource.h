#pragma once

#include <MagnetaRT/Engine/Engine.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace eacp::GPU
{
class Device;
}

namespace MRT::EDSL
{
// MusicCoCa's style tokens: 12 RVQ levels of the prompt's embedding.
inline constexpr auto styleTokenCount = 12;
using StyleTokens = std::array<std::int32_t, styleTokenCount>;

// One frame of SpectroStream codes: 12 RVQ levels, each in [0, 1024).
inline constexpr auto codecLevelCount = 12;
using FrameCodes = std::array<std::int32_t, codecLevelCount>;

// The conditioning after the 12 MusicCoCa slots: 128 piano-roll pitches and
// the drums slot, as mlx_engine.cpp's populate_condition_tokens writes them,
// offset included (7 + raw token, or 6 masked).
inline constexpr auto noteConditionCount = 128 + 1;
using NoteConditions = std::array<std::int32_t, noteConditionCount>;

// Everything masked: no notes held, drums not suppressed.
NoteConditions maskedNoteConditions();

// What the engine hands the source with every frame: a snapshot of the
// controls, taken on the inference thread, so a source never touches the
// atomics and locks the setters write.
struct FrameControls
{
    Sampling sampling;

    // The prompt's style tokens, when there is a prompt that encoded.
    // maskStyle: all 12 levels masked (what the silent prefill conditions
    // on), whatever hasStyle says.
    bool hasStyle = false;
    bool maskStyle = false;
    StyleTokens style {};

    // The piano roll and drums slot (see NoteConditions).
    NoteConditions notes = maskedNoteConditions();

    // Frames generated since start(), this one excluded.
    std::uint64_t frameIndex = 0;
};

// Where an EDSLEngine's codec tokens come from: 12 SpectroStream RVQ codes per
// 40 ms frame. The Depthformer LM (DepthformerTokenSource) is the real one;
// ReplayTokenSource, which plays back recorded codes, is a stand-in for
// testing the engine around it.
//
// Constructed on the controller thread and handed to the engine; from then on
// every call but getName() and hasContext() comes from the engine's inference
// thread, which owns the GPU Device the source is given, so a source keeps its
// GPU state on that Device and needs no locking of its own.
class FrameTokenSource
{
public:
    virtual ~FrameTokenSource() = default;

    // Any thread. For the engine's name: "replaying codec_reference".
    virtual std::string getName() const = 0;

    // Inference thread, once per load, after the engine has brought up its
    // Device and the codec: load weights, build kernels and buffers there.
    virtual LoadResult prepare(eacp::GPU::Device& device) = 0;

    // Inference thread, before the engine's thread ends (on unload, or a
    // failed load): release everything made on the Device.
    virtual void release() = 0;

    // Inference thread: back to the start of a stream (the factory state).
    virtual void reset() = 0;

    // Whether the source conditions on the prompt's style at all; a source
    // that does not leaves the engine's prompt state at None.
    virtual bool usesStyle() const = 0;

    // Inference thread: the next frame's 12 codes. False when the source has
    // nothing (the engine then writes silence and counts nothing as made).
    virtual bool nextFrame(const FrameControls& controls, std::span<std::int32_t> codes) = 0;

    // ---- Context: optional ----------------------------------------------
    // A source that keeps a model context can hand it out as bytes, take it
    // back, be teacher-forced through known codes and be reseeded. The
    // defaults say it cannot.

    // Any thread: whether the calls below work.
    virtual bool hasContext() const { return false; }

    // What saveState()'s bytes belong to ("mrt2_small depthformer/1"): a
    // state is only loaded into a source that reports the same.
    virtual std::string getStateKind() const { return {}; }

    // Inference thread, after prepare(). The live state.
    virtual std::vector<std::uint8_t> saveState() { return {}; }

    // Inference thread: the live state becomes `state`. False, with the
    // reason, when it does not fit.
    virtual bool loadState(std::span<const std::uint8_t>, std::string& error)
    {
        error = "this token source has no context";
        return false;
    }

    // Inference thread: magentart's prefill_with_token_array. Feeds frames
    // 0..N-2 of `codes` (N frames of 12, frame-major) through the model as if
    // it had generated them, under `controls`' conditioning, and leaves frame
    // N-1 as the previous frame, which the next nextFrame() embeds first.
    virtual bool prefill(std::span<const std::int32_t>, const FrameControls&) { return false; }

    // Inference thread: magentart's seed rotation. A nonzero rotation
    // replaces the sampler's random state with one derived from it; the
    // engine calls it after every reset() or loadState().
    virtual void rotateSeed(int) {}
};
} // namespace MRT::EDSL
