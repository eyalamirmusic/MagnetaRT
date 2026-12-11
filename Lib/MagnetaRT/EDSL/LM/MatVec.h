#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// y = W x (+ bias) (-> activation) for one token, which is every projection of
// the depthformer at batch 1: a matrix-vector product whose cost is the bytes
// of W it streams, so the whole design is about reading those at full width.
//
// Weights are [rows, columns] row-major, one output's input row contiguous,
// as MLX stores a Dense / QuantizedMatmul weight (see QuantizedWeights.h):
//
//   Weights::Affine8   weights = MLX's uint32 words [rows, columns / 4],
//                      scales / biases = bf16 [rows, columns / 64]:
//                      w = scale * q + bias, group 64 along the input dim.
//                      columns a multiple of 64.
//   Weights::BFloat16  weights = bf16 [rows, columns]; scales / biases unused.
//                      columns a multiple of 8.
//
// Layout of one SIMD group's work: each SIMD group owns rowsPerSimdGroup
// consecutive output rows and walks the input with its 32 lanes side by side,
// lane l taking the 16-byte weight record at l, l + 32, ... — so a SIMD group
// reads 512 contiguous bytes of each row per step, and every row's records are
// one 16-byte load each (readUInt8x16: 16 weights; bf16: 8). The input record
// a lane needs is read once per step and shared across the SIMD group's rows.
// Per affine record the dequantisation is folded out of the inner product:
//
//   sum_k x_k (s q_k + b) = s * dot(q, x) + b * sum(x)
//
// so a record costs four dot products, one sum and two multiply-adds whatever
// the scale. simdSum folds each row; the lane whose index is the row's slot
// stores it.
//
// The rows computed are [rowStart, rowStart + rowCount) of W, stored at output
// [0, rowCount): that is the sliced logits (one level's 1024 rows of the
// 12294-row to_logits), and the whole matrix at rowStart 0. inputCount rows of
// x ([inputCount, columns], contiguous) give inputCount output rows, at
// outputOffset + m * outputStride (outputStride 0 means rowCount) — batch > 1
// is not a decode step's shape, but cross-attention K/V over a few encoder
// frames is.
//
// The bias, when enabled, is f32 [rows of W] and indexed by the weight row.
// The activation is applied after the bias: GeluTanh is the feed-forward's
// first Dense, Softcap the logits' cap * tanh(x / cap).
//
// dispatch(pass, rowCount, inputCount) sets the two counts and dispatches; a
// group is simdGroups SIMD groups of 32, so groupCount = ceil(rowCount /
// rowsPerGroup) * inputCount. Rows past rowCount in the last group read the
// last row (so their loads stay inside W) and store nothing.
struct MatVec final : ComputeProgram
{
    enum class Weights
    {
        Affine8,
        BFloat16
    };

    enum class Activation
    {
        None,
        GeluTanh,
        Softcap
    };

    struct Options
    {
        Weights weights = Weights::Affine8;
        Activation activation = Activation::None;
        bool bias = false;
        // Mirror MLX's bf16 compute dtype at the store: the product rounded
        // to bf16, the bias added and rounded again, and the activation
        // computed as MLX does on a bf16 array, every operation rounded
        // (geluTanhBFloat16, softcapBFloat16: the depthformer caps its bf16
        // logits before the f32 cast). The accumulation itself is f32 either
        // way, as MLX's qmv kernel is.
        bool roundToBFloat16 = false;
        // Measured on an M4 Max (cold weights): 2 rows per SIMD group, 2 SIMD
        // groups per group is at or near the best at every model shape; 8
        // rows is markedly slower (fewer groups in flight).
        int rowsPerSimdGroup = 2;
        int simdGroups = 2;
        // Affine8 only: walk the input the way MLX's qmv_fast kernel does for
        // 8-bit weights, so the f32 sums are added in the same order — lane
        // l takes the 8 elements at k + 8 l, k stepping by 256; per chunk
        // sum(x) and dot(q, x) are each accumulated left to right, and
        // scale * dot + bias * sum is added to the lane's total; the lanes
        // are then folded by simdSum. Costs some bandwidth (8-byte loads).
        bool mlxOrder = false;
    };

    MatVec();
    explicit MatVec(Options optionsToUse);

    void define() override;

    // How many threads a dispatch of rowCount outputs over inputCount input
    // rows runs: whole groups, since the folds are collective. The CPU
    // interpreter dispatches this same count.
    int threadCount(int rowCountToUse, int inputCountToUse = 1) const;

    // Sets rowCount / inputCount and dispatches threadCount() threads.
    void dispatch(ComputePass& pass, int rowCountToUse, int inputCountToUse = 1);

    const Options options;
    const int rowsPerGroup;

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> weights;
    Uniform<InputBuffer> scales;
    Uniform<InputBuffer> biases;
    Uniform<InputBuffer> bias;
    Uniform<OutputBuffer> output;

    // The input dim of W (and the length of one x row).
    Uniform<UInt> columns;
    Uniform<UInt> rowStart;
    Uniform<UInt> rowCount;
    Uniform<UInt> inputCount;
    Uniform<UInt> outputOffset;
    Uniform<UInt> outputStride;
    Uniform<Float> cap;

    EACP_SHADER(input,
                weights,
                scales,
                biases,
                bias,
                output,
                columns,
                rowStart,
                rowCount,
                inputCount,
                outputOffset,
                outputStride,
                cap)
};
} // namespace MRT::EDSL
