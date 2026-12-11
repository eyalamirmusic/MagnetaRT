#pragma once

#include "FrameTokenSource.h"

#include <vector>

namespace MRT::EDSL
{
// Plays back recorded codec tokens: an int32 [frames, 12] tensor in a
// safetensors file — by default codec.codes in Tools/Reference's
// codec_reference.safetensors, which make_reference.py recorded from the
// shipped model — looping at the end. Ignores the prompt and the sampling.
//
// Exists so the engine, its threading and the decoder run end to end before
// the Depthformer does; decoded from a fresh state, its first 50 frames are
// the reference audio.
class ReplayTokenSource final : public FrameTokenSource
{
public:
    explicit ReplayTokenSource(std::string path, std::string tensorName = "codec.codes");

    std::string getName() const override;

    LoadResult prepare(eacp::GPU::Device& device) override;
    void release() override;
    void reset() override;
    bool usesStyle() const override;
    bool nextFrame(const FrameControls& controls, std::span<std::int32_t> codes) override;

    int frameCount() const { return (int) (codes.size() / styleTokenCount); }

private:
    std::string path;
    std::string tensorName;
    std::vector<std::int32_t> codes;
    int next = 0;
};
} // namespace MRT::EDSL
