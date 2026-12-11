#pragma once

#include "../Reduce.h"

namespace MRT::EDSL
{
// LayerNorm with scale and bias, over rows of rowLength:
//   y = (x - mean) * rsqrt(var + epsilon) * scale + bias,  var = mean((x - mean)^2)
// in f32 — the depthformer's final Fp32LayerNormalization (epsilon 1e-6) and
// the encoder's encoder_ln, which mx.fast.layer_norm computes the same way.
// One group per row: dispatchRows(pass, rowCount). Two walks and two folds:
// the mean, then the centred sum of squares, so a row with a large offset
// does not cancel.
struct LayerNorm final : ReducingProgram
{
    static constexpr auto defaultEpsilon = 1e-6f;

    // roundOutput: y rounded to bf16 at the store, as Fp32LayerNormalization
    // casts its f32 result back to the bf16 input dtype.
    //
    // mlxOrder: the f32 arithmetic of MLX's layer_norm_single_row, bit for
    // bit — thread t owns elements 8t..8t+7 (sequential sums, fma'd squares),
    // MLX's threadgroup_sum (simd_sum, the SIMD groups' sums in a zeroed
    // 32-slot scratch, simd_sum again), correctly rounded division and rsqrt,
    // and y = fma(scale, centred * rsqrt, bias). Rows up to 8 * laneCount.
    explicit LayerNorm(int laneCount = 256, bool roundOutput = false, bool mlxOrder = false);

    void define() override;

    const bool rounding;
    const bool mlx;

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> scale;
    Uniform<InputBuffer> bias;
    Uniform<OutputBuffer> output;
    Uniform<UInt> rowLength;
    Uniform<Float> epsilon;

    EACP_SHADER(input, scale, bias, output, rowLength, epsilon)
};

// The end of a primer_hybrid sublayer and, optionally, the start of the next
// one, in one dispatch:
//
//   residual += rmsNorm(sublayer) * weight             (the post-norm residual)
//   normalised = rmsNorm(residual) * nextWeight        (NextNorm only: the next
//                                                       sublayer's pre-norm)
//
// rmsNorm(x) = x * rsqrt(mean(x^2) + epsilon), T5's form (the weight is the
// scale itself, as RMSNorm::Scale::Weight). residual is updated in place; one
// group per row, dispatchRows(pass, rowCount) — at a decode step one row of
// the model width. Each lane re-reads the residual elements it wrote itself,
// so the second fold needs no barrier between the update and its walk.
//
// Options::roundToBFloat16 mirrors MLX's bf16 activations, the statistics
// staying f32 (mx.fast.rms_norm): every normalised value is
// bf16(weight * bf16(x * inverseRms)), and the residual sum is rounded too.
// Options::addSublayer false skips the residual update and only normalises
// (residual -> normalised): the first sublayer's pre-norm.
// Options::mlxOrder computes each mean square as MLX's rms_single_row does,
// bit for bit: thread t owns elements 4t..4t+3 (an fma chain of squares),
// MLX's two-level simd_sum through a zeroed 32-slot scratch, then a correctly
// rounded division and rsqrt (metal::precise::rsqrt rounds correctly; eacp's
// fast-math one does not). Rows up to 4 * laneCount.
struct ResidualRMSNorm final : ReducingProgram
{
    static constexpr auto defaultEpsilon = 1e-6f;

    struct Options
    {
        bool nextNorm = true;
        int laneCount = 256;
        bool roundToBFloat16 = false;
        bool addSublayer = true;
        bool mlxOrder = false;
    };

    explicit ResidualRMSNorm(bool nextNorm = true, int laneCount = 256);
    explicit ResidualRMSNorm(Options optionsToUse);

    void define() override;

    const Options options;
    const bool withNextNorm;

    Uniform<InputBuffer> sublayer;
    Uniform<InputBuffer> weight;
    Uniform<InputBuffer> nextWeight;
    Uniform<OutputBuffer> residual;
    Uniform<OutputBuffer> normalised;
    Uniform<UInt> rowLength;
    Uniform<Float> epsilon;

    EACP_SHADER(sublayer, weight, nextWeight, residual, normalised, rowLength, epsilon)
};
} // namespace MRT::EDSL
