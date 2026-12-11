#pragma once

#include <MagnetaRT/Core/Core.h>

#include <cstdint>

namespace MRT::EDSL
{
// The host side of the weight layouts the LM kernels read: MLX's affine 8-bit
// quantization, exactly as mx.quantize(w, group_size=64, bits=8) leaves it, and
// plain bf16. A loader hands the checkpoint's arrays over byte for byte; the
// functions here build the same layout from floats (for tests) and read it
// back (for scalar references).
//
// **Affine8, MLX's packing** (mlx/ops.cpp affine_quantize / affine_dequantize,
// mode "affine", bits 8, group 64, transpose=True in QuantizedMatmul):
//
//   words   uint32 [rows, columns / 4]   the quantized bytes, four to a word,
//                                         element 4j+i in bits 8i..8i+7 of
//                                         word j (low byte first), i.e. the
//                                         bytes in memory are the elements in
//                                         row-major order. Unsigned, 0..255.
//   scales  bf16   [rows, columns / 64]  one per group of 64 consecutive
//   biases  bf16   [rows, columns / 64]  elements along a row (the input dim)
//
//   w[r, c] = scales[r, c / 64] * q[r, c] + biases[r, c / 64]
//
// A row is one output of y = W x (MLX stores the weight [out, in] and
// QuantizedMatmul with transpose=True computes x W^T). columns must be a
// multiple of 64. The scale and bias arrays are padded here to a multiple of
// four bf16s, since the GPU reads them in whole words; a loader copying MLX's
// arrays pads the same way (the padding is never read for a real group).
struct Affine8Matrix
{
    static constexpr int groupSize = 64;

    int rows = 0;
    int columns = 0;

    Vector<std::uint32_t> words;
    Vector<std::uint16_t> scales;
    Vector<std::uint16_t> biases;

    int groupsPerRow() const { return columns / groupSize; }

    // The dequantized element, in float, from the bf16 scale and bias widened
    // exactly: scale * q + bias with a single rounding at the end of each op,
    // which is what the kernels compute as well.
    float weight(int row, int column) const;
    std::uint8_t quantized(int row, int column) const;

    // mx.dequantize's value: weight() rounded once to bf16.
    float weightAsBFloat16(int row, int column) const;
};

// A weight stored as bf16 bits, row-major [rows, columns]; padded to a
// multiple of eight elements so every 16-byte record read stays inside it.
struct BFloat16Matrix
{
    int rows = 0;
    int columns = 0;
    Vector<std::uint16_t> values;

    float weight(int row, int column) const;
};

// MLX's affine quantizer, in float: per group the scale is (max - min) / 255,
// signed so the edge of larger magnitude maps to q = 0 exactly, bias that edge,
// q = round((w - bias) / scale) clamped to 0..255; scale and bias then stored
// as bf16. Close to MLX's own rather than bit-identical (MLX rounds through
// its compute dtype); what the kernels are tested against is the dequantized
// layout itself, not this quantizer.
Affine8Matrix quantizeAffine8(const Vector<float>& values, int rows, int columns);

BFloat16Matrix toBFloat16(const Vector<float>& values, int rows, int columns);

// bf16 bits to float and back, round to nearest even: eacp's own encoding.
float fromBFloat16(std::uint16_t bits);
std::uint16_t toBFloat16(float value);

// A run of 16-bit or 32-bit words seen as the run of floats a GPU InputBuffer
// (and the CPU interpreter's binding of one) holds. Bit copies, padded with
// zero to whole words.
Vector<float> asFloatWords(const Vector<std::uint32_t>& words);
Vector<float> asFloatWords(const Vector<std::uint16_t>& halves);
} // namespace MRT::EDSL
