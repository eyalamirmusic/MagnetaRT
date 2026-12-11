#pragma once

#include "Reduce.h"

namespace MRT::EDSL
{
// y = x * rsqrt(mean(x^2) + epsilon) * scale, over rows of rowLength elements,
// with weight one row long and shared by every row. No mean subtraction, no
// bias.
//
// The scale is the weight itself (T5's LayerNorm, which is what the T5X-based
// Magenta RealTime models use) or 1 + weight (Gemma's RMSNorm, whose
// checkpoints store the weight centred on zero). Which one is a property of
// the generated shader, chosen at construction, rather than folded into the
// weight by a loader: the bytes in the buffer stay the bytes in the checkpoint.
//
// One group per row: dispatchRows(pass, rowCount). The sum of squares is a
// strided walk and one group reduction, accumulated in float32.
//
// The row length and epsilon are uniforms, so one compiled pipeline serves
// every norm of a model whose layers share a lane count.
struct RMSNorm final : ReducingProgram
{
    enum class Scale
    {
        Weight,
        OnePlusWeight
    };

    // T5's layer_norm_epsilon, and Gemma's rms_norm_eps. Inside the square
    // root: rsqrt(mean + eps).
    static constexpr auto defaultEpsilon = 1e-6f;

    explicit RMSNorm(Scale scaleToUse = Scale::Weight, int laneCount = groupWidth);

    void define() override;

    const Scale scale;

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> weight;
    Uniform<OutputBuffer> output;
    Uniform<UInt> rowLength;
    Uniform<Float> epsilon;

    EACP_SHADER(input, weight, output, rowLength, epsilon)
};
} // namespace MRT::EDSL
