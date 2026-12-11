#pragma once

#include "../Weights/SafeTensors.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace MRT::EDSL
{
// Magenta RealTime's mrt2_small language model (the depthformer: encoder,
// 12-layer temporal transformer, 2-layer depth transformer over the 12 RVQ
// levels), one 40 ms frame per step(), on the GPU.
//
// Weights: Tools/Reference's mrt2_small_weights_q8.safetensors (8-bit affine
// matrices, group 64; see Tools/Reference/README.md). The file must outlive
// this object: its matrices are bound where they lie when aligned.
//
// State, all on the GPU: the temporal self- and cross-attention KV rings of
// each layer (41 past frames + the current one, plus one learned sink), the
// previous frame's 12 tokens, and the step count. reset() goes back to the
// first frame (SOS tokens, empty caches).
//
// Numerics follow the shipped mrt2_small.mlxfn (MLX, bf16 compute dtype),
// which the Python reference reproduces bit for bit: every activation is
// rounded to bf16 where MLX stores a bf16 array — projections, bias adds,
// each operation of the tanh GELU and of the logit soft cap, the scaled
// query, attention outputs, both RMSNorm roundings, residual sums — while
// accumulations, norm statistics and softmax stay f32. The MuLan embedding
// sum is bf16 in MLX's reduction order, and the projections (MatVec's
// mlxOrder) and attention (WindowAttention) add their f32 terms in exactly
// the order MLX's qmv_fast and sdpa_vector kernels do, with the same fmas.
// The norms likewise reduce in the order of MLX's rms_norm / layer_norm
// kernels, and where MLX is precise (division, rsqrt, tanh near zero) the
// fast-math results are refined to the correctly rounded ones. That is what
// greedy parity needs: the logits tie or sit one bf16 ulp apart often, and
// one flipped activation changes the tokens a few frames later. Against the
// reference: every recorded tensor of 20 frames identical, and 120/120
// frames of tokens.
//
// One step() is one command buffer: encoder, temporal stack, and the depth
// loop with its 12 samplers, the samples feeding the next level on the GPU.
// The Gumbel noise of sampled mode is generated on the host per frame
// (seeded, reproducible) and uploaded with the frame's inputs.
class Depthformer
{
public:
    static constexpr auto levelCount = 12;
    static constexpr auto codebookSize = 1024;
    static constexpr auto reservedTokens = 6;
    static constexpr auto vocabSize = reservedTokens + levelCount * codebookSize;
    static constexpr auto encoderChannels = 144;
    // MusicCoCa + piano roll + drums: the ids MRT's engine builds per frame.
    static constexpr auto conditionTokenCount = 12 + 128 + 1;
    static constexpr auto conditionOffset = 7; // raw token + 7; 6 is masked
    static constexpr auto maskedConditionToken = 6;
    // Leave a level to the sampler.
    static constexpr std::int32_t noForcedToken = -1;

    struct Conditioning
    {
        // As mlx_engine.cpp's populate_condition_tokens writes them, offset
        // included: 12 MusicCoCa (raw + 7, or 6 masked), 128 piano-roll
        // pitches, 1 drums.
        std::array<std::int32_t, conditionTokenCount> tokens {};

        // Raw CFG scales, binned like the shipped graph does (offset 7).
        float cfgMusicCoCa = 3.f;
        float cfgNotes = 1.f;
        float cfgDrums = 1.f;

        // All masked (6), CFG (3, 1, 1).
        Conditioning();

        // Sets the 12 MusicCoCa slots from raw codes (-1 = masked); the last
        // maskedTailLevels levels are masked whatever their code (MRT's
        // engine masks the last 6).
        void setMusicCoCa(std::span<const int> rawCodes, int maskedTailLevels = 0);
    };

    struct Sampling
    {
        // 0 is greedy (argmax; top_k then makes no difference).
        float temperature = 1.f;
        // 0 or >= 1024 keeps every logit.
        int topK = 40;
    };

    // The 144 encoder ids: the 141 tokens and the three binned CFG scales.
    static std::array<std::int32_t, encoderChannels> encoderIds(const Conditioning& conditioning);

    // _discretize_cfg_token with the shipped graph's offset of 7:
    // round((clip(value, -1, -1 + step * maxBin) + 1) / step) + 7, half to
    // even; step 0.2 / maxBin 40 for MusicCoCa and notes, 1 / 8 for drums.
    static int cfgToken(float value, float step, int maxBin);

    // Throws SafeTensorsError when a tensor is missing or misshapen. Without a
    // Device, Device::shared(); with one, every buffer, pipeline and command
    // buffer is that Device's, so a thread with a Device of its own runs the
    // model there (construct, step and destroy on that thread).
    explicit Depthformer(const SafeTensorsFile& weights);
    Depthformer(const SafeTensorsFile& weights, eacp::GPU::Device& device);
    ~Depthformer();

    // Matrices recordRange() had to copy because the file does not place
    // them on a 16-byte boundary: 0 for the 256-byte aligned files
    // export_weights.py writes.
    int alignedCopyCount() const;

    // The first frame again: SOS previous tokens, empty KV caches, step 0,
    // and the noise generator reseeded.
    void reset(std::uint64_t seed = 0);

    // One frame: writes the 12 sampled unique ids (6 + level * 1024 + code)
    // to uniqueIds and, if not empty, the codes (0..1023) to codes. forced,
    // if not empty, holds 12 unique ids or noForcedToken per level; a forced
    // level's id is the output and what later levels and frames see.
    void step(const Conditioning& conditioning,
              const Sampling& sampling,
              std::span<std::int32_t> uniqueIds,
              std::span<std::int32_t> codes = {},
              std::span<const std::int32_t> forced = {});

    int stepCount() const;

    // ---- Context ----------------------------------------------------------

    // The previous frame becomes these 12 codes (0..1023, level order): the
    // next step() or advance() embeds them as its temporal input. What
    // magentart's prefill writes into the graph's previous_frame slot.
    void setPreviousCodes(std::span<const std::int32_t> codes);

    // One teacher-forced frame: `codes` become the previous frame, and the
    // encoder and the temporal stack run on them under `conditioning`, so
    // every layer's KV rings take the frame as step() would; the step count
    // goes up by one. The depth loop is skipped: it has no state across
    // frames, and magentart's prefill forces its output anyway. N-1 of these
    // and a setPreviousCodes() are magentart's prefill_with_token_array.
    void advance(const Conditioning& conditioning, std::span<const std::int32_t> codes);

    // The whole state as bytes: the step count, the previous frame, every
    // temporal layer's self- and cross-attention KV rings, and the noise
    // generator. loadState() takes back what saveState() gave (false, with
    // the reason, for anything else).
    std::vector<std::uint8_t> saveState() const;
    bool loadState(std::span<const std::uint8_t> bytes, std::string& error);

    // Reseeds the noise generator only.
    void reseed(std::uint64_t seed);

    // Debug taps. When on, step() also snapshots the residual stream after
    // every temporal layer and after each of layer 0's sublayers (a few
    // extra copy dispatches); the depth taps (input, hidden, logits per
    // level) and the encoder / temporal outputs are always kept.
    void setCapture(bool shouldCapture);

    enum class Tap
    {
        EncoderOut,        // [256]
        TemporalInput,     // [1024]
        TemporalOut,       // [1024]
        TemporalLayers,    // [12, 1024]       (capture)
        Layer0SelfAttn,    // [1024]           (capture)
        Layer0CrossAttn,   // [1024]           (capture)
        Layer0Ffn,         // [1024]           (capture)
        DepthInput,        // [12, 1024]
        DepthHidden,       // [12, 768]
        DepthLogits        // [12, 1024]       softcapped, the level's window
    };

    Vector<float> read(Tap tap) const;

    // Debug: snapshot every intermediate of one temporal layer (-1: none) in
    // the next steps, readable with readProbe(i), i in probe order:
    //   0 self pre-norm, 1 q, 2 k, 3 v, 4 attention, 5 out proj,
    //   6 residual, 7 cross pre-norm, 8 q, 9 attention, 10 out proj,
    //   11 residual, 12 ffn pre-norm, 13 fc1 + gelu [4096], 14 fc2,
    //   15 layer output.
    void setProbeLayer(int layer);
    Vector<float> readProbe(int index) const;
    static constexpr auto probeCount = 16;

    // How the last step() went.
    struct Stats
    {
        int dispatches = 0;
        int commandBuffers = 0;
        double wallMilliseconds = 0.0;   // encode + commit + wait + readback
        double encodeMilliseconds = 0.0; // CPU recording only
        double gpuMilliseconds = 0.0;    // the command buffer, end to end
        double encoderMilliseconds = 0.0;  // GPU, per pass (when timed)
        double temporalMilliseconds = 0.0;
        double depthMilliseconds = 0.0;
    };

    const Stats& lastStats() const;

    // Encoder, temporal stack and depth loop as three labelled passes, so
    // lastStats() splits the GPU time (passes serialise either way).
    void setTimedPasses(bool shouldTime);

private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace MRT::EDSL
