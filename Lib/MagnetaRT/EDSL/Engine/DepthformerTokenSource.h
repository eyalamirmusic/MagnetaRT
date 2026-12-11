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
// - Notes and drums: the engine's piano roll and drums slot
//   (FrameControls::notes), as populate_condition_tokens writes them.
// - Sampling: temperature and top-k as given (temperature 0 is greedy); the
//   MusicCoCa, notes and drums CFG scales as given (the shipped graph is
//   CFG-distilled: the scales are binned into three more encoder tokens).
//
// Context: the Depthformer's whole state (KV rings, previous frame, step
// count, noise generator) as bytes, teacher-forced prefill, and seed
// rotation. The noise generator starts from the seed (by default 42, after
// the mx.random.key(42) of magentart's factory state), so a reset plays the
// same take again; a seed rotation r reseeds it with seed + r, as magentart
// re-keys with 42 + r. (The noise itself is the EDSL port's own, not MLX's,
// so sampled — not greedy — output differs from Magenta's either way.)
//
// Everything GPU-side lives on the Device prepare() is given.
class DepthformerTokenSource final : public FrameTokenSource
{
public:
    // magentart's kDefaultMusicCoCaTokensPiano.
    static constexpr StyleTokens defaultStyle {
        325, 98, 979, 657, 802, 453, 475, 622, 729, 934, 567, 782};
    static constexpr int maskedStyleLevels = 6;
    static constexpr std::uint64_t defaultSeed = 42;

    explicit DepthformerTokenSource(std::string path = getDefaultDepthformerWeightsPath(),
                                    std::optional<std::uint64_t> seed = std::nullopt);
    ~DepthformerTokenSource() override;

    std::string getName() const override;

    LoadResult prepare(eacp::GPU::Device& device) override;
    void release() override;
    void reset() override;
    bool usesStyle() const override;
    bool nextFrame(const FrameControls& controls, std::span<std::int32_t> codes) override;

    bool hasContext() const override;
    std::string getStateKind() const override;
    std::vector<std::uint8_t> saveState() override;
    bool loadState(std::span<const std::uint8_t> state, std::string& error) override;
    bool prefill(std::span<const std::int32_t> codes, const FrameControls& controls) override;
    void rotateSeed(int rotation) override;

    // Inference thread, after prepare(): the model, for its stats.
    const Depthformer* getModel() const { return model.get(); }

private:
    std::string path;
    std::uint64_t seed;
    std::unique_ptr<SafeTensorsFile> file;
    std::unique_ptr<Depthformer> model;
};
} // namespace MRT::EDSL
