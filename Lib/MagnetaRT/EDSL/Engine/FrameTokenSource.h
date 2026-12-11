#pragma once

#include <MagnetaRT/Engine/Engine.h>

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace eacp::GPU
{
class Device;
}

namespace MRT::EDSL
{
// MusicCoCa's style tokens: 12 RVQ levels of the prompt's embedding.
inline constexpr auto styleTokenCount = 12;
using StyleTokens = std::array<std::int32_t, styleTokenCount>;

// What the engine hands the source with every frame: a snapshot of the
// controls, taken on the inference thread, so a source never touches the
// atomics and locks the setters write.
struct FrameControls
{
    Sampling sampling;

    // The prompt's style tokens, when there is a prompt that encoded.
    bool hasStyle = false;
    StyleTokens style {};

    // Frames generated since start(), this one excluded.
    std::uint64_t frameIndex = 0;
};

// Where an EDSLEngine's codec tokens come from: 12 SpectroStream RVQ codes per
// 40 ms frame. The Depthformer LM (MRT::EDSL::Depthformer, being wired in
// Lib/MagnetaRT/EDSL/LM) will be one; ReplayTokenSource, which plays back
// recorded codes, is the stand-in until then.
//
// Constructed on the controller thread and handed to the engine; from then on
// every call but getName() comes from the engine's inference thread, which
// owns the GPU Device the source is given, so a source keeps its GPU state on
// that Device and needs no locking of its own.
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

    // Inference thread, on every start(): back to the start of a stream.
    virtual void reset() = 0;

    // Whether the source conditions on the prompt's style at all; a source
    // that does not leaves the engine's prompt state at None.
    virtual bool usesStyle() const = 0;

    // Inference thread: the next frame's 12 codes. False when the source has
    // nothing (the engine then writes silence and counts nothing as made).
    virtual bool nextFrame(const FrameControls& controls, std::span<std::int32_t> codes) = 0;
};
} // namespace MRT::EDSL
