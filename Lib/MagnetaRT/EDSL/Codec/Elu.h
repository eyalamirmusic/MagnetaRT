#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// ELU with alpha 1, the activation every SpectroStream decoder block opens
// with (sequence_layers' Elu, which is mlx.nn.elu):
//
//   elu(x) = x            for x > 0
//            exp(x) - 1   otherwise
//
// exp(x) - 1 rather than expm1(x), since that is what mlx.nn.elu computes. The
// exponent is clamped at zero so the branch select() discards never overflows
// to infinity, which Metal's fast math is entitled to assume never happens.
//
// The convolutions take it as an input transform (Conv2d's applyEluToInput),
// which is how the decoder should use it; the standalone kernel below is for
// the places where an activated tensor is needed as such.
inline Float elu(const Float& x)
{
    return select(x > 0.f, x, exp(min(x, 0.f)) - 1.f);
}

// output[i] = elu(input[i]) over a flat buffer: dispatch(pass, count). Input
// and output must be different buffers (see InputBuffer's rule on aliasing).
struct Elu final : ComputeProgram
{
    Elu() { compile(); }

    void define() override
    {
        auto i = threadId();
        write(output, i, elu(input[i]));
    }

    void dispatch(ComputePass& pass, int count) { pass.dispatch(*this, count); }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;

    EACP_SHADER(input, output)
};
} // namespace MRT::EDSL
