#pragma once

#include "FrameTokenSource.h"

#include <cstdint>
#include <memory>
#include <optional>

namespace MRT::EDSL
{
class Depthformer;
class SafeTensorsFile;

// The LM weights DepthformerTokenSource loads by default:
// <edsl>/mrt2_small_weights_q8.safetensors, or $MAGNETA_EDSL_LM.
std::string getDefaultDepthformerWeightsPath();

// The codec tokens from the mrt2_small Depthformer (MRT::EDSL::Depthformer),
// conditioned the way magentart's MLXEngine conditions the shipped graph:
//
// - Style: the prompt's 12 MusicCoCa tokens, of which only the coarsest 6
//   steer (magentart's kMusicCoCaMaskedTailLevels masks the finer 6). With no
//   style yet, magentart's default tokens, its encoding of "piano" — what it
//   plays before its first prompt has encoded, and what MagentaEngine plays
//   with an empty prompt.
// - Notes and drums: masked (no MIDI; drums not suppressed).
// - Sampling: temperature and top-k as given (temperature 0 is greedy);
//   guidance is the MusicCoCa CFG scale, as MagentaEngine maps it, and the
//   notes and drums scales stay at magentart's defaults, 5 and 1.
//
// Everything GPU-side lives on the Device prepare() is given.
class DepthformerTokenSource final : public FrameTokenSource
{
public:
    // magentart's kDefaultMusicCoCaTokensPiano.
    static constexpr StyleTokens defaultStyle {
        325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782};
    static constexpr int maskedStyleLevels = 6;
    static constexpr float notesGuidance = 5.f;
    static constexpr float drumsGuidance = 1.f;

    // Without a seed, every reset() draws a fresh one, so each start() plays
    // something new; with one, every reset() reuses it (reproducible runs).
    explicit DepthformerTokenSource(std::string path = getDefaultDepthformerWeightsPath(),
                                    std::optional<std::uint64_t> seed = std::nullopt);
    ~DepthformerTokenSource() override;

    std::string getName() const override;

    LoadResult prepare(eacp::GPU::Device& device) override;
    void release() override;
    void reset() override;
    bool usesStyle() const override;
    bool nextFrame(const FrameControls& controls, std::span<std::int32_t> codes) override;

    // Inference thread, after prepare(): the model, for its stats.
    const Depthformer* getModel() const { return model.get(); }

private:
    std::string path;
    std::optional<std::uint64_t> seed;
    std::unique_ptr<SafeTensorsFile> file;
    std::unique_ptr<Depthformer> model;
};
} // namespace MRT::EDSL
