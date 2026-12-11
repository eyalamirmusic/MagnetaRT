#pragma once

#include "../KernelTypes.h"

#include <cmath>

namespace MRT::EDSL
{
// The pointwise functions the LM's kernels apply, as EDSL expressions, so a
// fused store and a standalone pass compute the same thing.

// GELU, tanh approximation (jax.nn.gelu(approximate=True), which is what the
// T5X / sequence_layers feed-forward uses):
//   0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
// saturatingTanh, since the cube makes a large activation's argument large
// and Metal's fast-math tanh is NaN out there.
inline Float geluTanh(const Float& x)
{
    auto inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.f + saturatingTanh(inner));
}

// cap * tanh(x / cap): the logits soft cap (30 for Magenta RT's to_logits).
inline Float softcap(const Float& x, const Float& cap)
{
    return cap * saturatingTanh(x / cap);
}

// x rounded to the nearest bf16 (ties to even) and widened back: what MLX's
// bf16 compute dtype does to a value it stores. Integer arithmetic in every
// backend's helper, so bit-identical everywhere.
inline Float roundToBFloat16(const Float& x)
{
    return unpackBFloat16x2(packBFloat16x2(float2(x, x))).x();
}

inline eacp::GPU::Float4 roundToBFloat16x4(const eacp::GPU::Float4& x)
{
    return float4(unpackBFloat16x2(packBFloat16x2(float2(x.x(), x.y()))),
                  unpackBFloat16x2(packBFloat16x2(float2(x.z(), x.w()))));
}

// MLX compiles its kernels without fast math, eacp with it, so where MLX's
// result is a correctly rounded f32 (division, metal::precise::rsqrt, which
// rounds correctly), the fast one is refined to it.

// x / d: the fast quotient, then one fma step on its exact remainder.
inline Float divideCorrectlyRounded(const Float& x, const Float& d)
{
    auto inverse = 1.f / d;
    auto quotient = x * inverse;
    return fma(fma(-quotient, d, x), inverse, quotient);
}

// 1 / sqrt(a): the fast estimate (a few ulps out), then one Newton step whose
// residual 1 - a y^2 is formed exactly (y^2 split into hi + lo by fma), so the
// step only misses where the true value sits within ~1e-6 ulp of a rounding
// boundary.
inline Float rsqrtCorrectlyRounded(const Float& a)
{
    auto y = rsqrt(a);
    auto hi = y * y;
    auto lo = fma(y, y, -hi);
    auto residual = fma(-a, lo, fma(-a, hi, 1.f));
    return fma(y * 0.5f, residual, y);
}

// tanh of a bf16 value, rounded to bf16 as MLX's precise tanh would be: the
// fast builtin matches it after rounding from 0.01 to 10 (checked over every
// bf16), saturatingTanh's tails are exact from 10 out, and below 0.01 the
// fast one drifts (and flushes under 1e-6) where tanh(x) rounds to x itself.
inline Float tanhOfBFloat16(const Float& x)
{
    return select(abs(x) < 0.01f, x, saturatingTanh(x));
}

// geluTanh as MLX computes nn.gelu_approx on a bf16 array: every operation's
// result rounded to bf16, the constants too (a Python float meeting a bf16
// array becomes bf16). This is not a rounding of geluTanh(x): on bf16 inputs
// the two differ in about half the outputs, by up to a few bf16 ulps.
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
inline Float geluTanhBFloat16(const Float& x)
{
    // bf16(0.044715) and bf16(sqrt(2 / pi)).
    constexpr auto cubeFactor = 0.044677734375f;
    constexpr auto tanhFactor = 0.796875f;

    auto cube = roundToBFloat16(x * x * x);
    auto inner = roundToBFloat16(x + roundToBFloat16(cubeFactor * cube));
    auto t = roundToBFloat16(tanhOfBFloat16(roundToBFloat16(tanhFactor * inner)));
    return roundToBFloat16(roundToBFloat16(0.5f * x) * roundToBFloat16(1.f + t));
}

// cap * tanh(x / cap) on a bf16 array, as the depthformer caps its bf16
// logits before casting them to f32: x / cap, tanh and * cap each rounded.
inline Float softcapBFloat16(const Float& x, const Float& cap)
{
    return roundToBFloat16(
        roundToBFloat16(tanhOfBFloat16(roundToBFloat16(divideCorrectlyRounded(x, cap)))) * cap);
}

// The host twins, for scalar references.
inline double geluTanhReference(double x)
{
    return 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
}

inline double softcapReference(double x, double cap)
{
    return cap * std::tanh(x / cap);
}
} // namespace MRT::EDSL
