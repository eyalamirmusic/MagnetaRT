#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// The sum of tokenCount embedding rows, dequantised as they are read, times a
// factor, optionally added to what the output already holds:
//
//   output[d] = (accumulate ? output[d] : 0)
//             + factor * sum_n table[idBase + ids[idsOffset + n] + n * idStride, d]
//
// for d in [0, dimension). The temporal transformer's input is the mean of
// the 12 RVQ levels' token embeddings times sqrt(1024): factor = 32 / 12;
// the depth transformer's input at level L > 0 is the previous level's one
// embedding times 32: tokenCount 1, factor 32. Unique ids are 6 + level *
// 1024 + code: pass unique ids with idBase 0 and idStride 0 (Sampler's
// output with idOffset = the window start is exactly that), or codes with
// idBase 6 and idStride 1024. The encoder's MuLan path sums (factor 1) and
// its regular embedding takes a mean (factor 1 / 132); accumulate lets two
// such gathers land in one buffer.
//
// The table is [vocab, dimension] in the layout MatVec reads (see
// QuantizedWeights.h): Weights::Affine8 (MLX words + bf16 scales / biases,
// group 64 along the dimension, so dimension a multiple of 64) or
// Weights::BFloat16 (dimension a multiple of 4). ids is a UInt buffer.
//
// An Affine8 row is dequantised as mx.dequantize does it, which is what MLX's
// QuantizedEmbedding calls: w = bf16(scale * q + bias), one rounding of the
// f32 result (checked against the reference's depth.input, which is
// bf16(that * 32) bit for bit; rounding the product and the sum separately
// is not). roundDequantized = false keeps the f32 value instead.
//
// One thread per four dims: dispatch(pass, dimension) runs dimension / 4
// threads, each reading one word of bytes (or one record of four bf16s) per
// token. Tiny next to any projection — it reads tokenCount rows.
struct EmbeddingSum final : ComputeProgram
{
    enum class Weights
    {
        Affine8,
        BFloat16
    };

    // How the rows are added up.
    //   Float32           in f32, in token order (MLX's f32 means, up to the
    //                     order of an f32 sum).
    //   BFloat16Strided8  in bf16 in the order MLX's reduction kernel adds
    //                     up to 16 rows of a bf16 array along an outer axis
    //                     (mx.sum of the MuLan path's 12 bf16 embeddings):
    //                     eight partial sums, row n into partial n % 8, each
    //                     add rounded, then the partials added in order 0..7,
    //                     each add rounded. Found by probing mx.sum on
    //                     [12, 768] bf16 (bit-exact; f32 accumulation is not:
    //                     ~58% of outputs differ). tokenCount <= 16.
    enum class Summation
    {
        Float32,
        BFloat16Strided8
    };

    struct Options
    {
        Weights weights = Weights::Affine8;
        bool roundDequantized = true;
        Summation summation = Summation::Float32;
        // The final factor * sum rounded to bf16 (MLX's f32 mean cast back
        // to the bf16 dtype).
        bool roundOutput = false;
    };

    explicit EmbeddingSum(Weights weightsToUse = Weights::Affine8, bool roundDequantized = true);
    explicit EmbeddingSum(Options optionsToUse);

    void define() override;

    void dispatch(ComputePass& pass, int dimensionToUse, int tokenCountToUse);

    const Options options;
    const Weights storage;
    const bool rounding;

    // ids[idsOffset + n] is token n's id: one level of a frame of samples.
    Uniform<UInt> idsOffset;

    Uniform<UIntInputBuffer> ids;
    Uniform<InputBuffer> table;
    Uniform<InputBuffer> scales;
    Uniform<InputBuffer> biases;
    Uniform<OutputBuffer> output;

    Uniform<UInt> dimension;
    Uniform<UInt> tokenCount;
    Uniform<UInt> idBase;
    Uniform<UInt> idStride;
    Uniform<UInt> accumulate;
    Uniform<Float> factor;

    EACP_SHADER(ids,
                table,
                scales,
                biases,
                output,
                dimension,
                tokenCount,
                idBase,
                idStride,
                accumulate,
                factor,
                idsOffset)
};
} // namespace MRT::EDSL
