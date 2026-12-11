#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// The elementwise passes, each in place on the buffer bound to `values` and
// dispatched one thread per element: dispatch(pass, count). Where a
// projection precedes them MatVec's fused activation is the cheaper path;
// these are for everything else.
//
//   Op::GeluTanh     values[i] = geluTanh(values[i])
//   Op::Softcap      values[i] = cap * tanh(values[i] / cap)
//   Op::Add          values[i] += addend[i]           (a residual add)
//   Op::Scale        values[i] *= factor
//   Op::Copy         values[i] = addend[i]            (a tap's snapshot)
//   Op::AverageBFloat16
//                    values[i] = bf16((values[i] + addend[i]) / 2)
//                    (the shipped graph's encoder branch mean, in f32)
struct Pointwise final : ComputeProgram
{
    enum class Op
    {
        GeluTanh,
        Softcap,
        Add,
        Scale,
        Copy,
        AverageBFloat16
    };

    explicit Pointwise(Op opToUse);

    void define() override;

    void dispatch(ComputePass& pass, int countToUse);

    const Op op;

    Uniform<OutputBuffer> values;
    Uniform<InputBuffer> addend;
    Uniform<UInt> count;
    Uniform<Float> cap;
    Uniform<Float> factor;

    EACP_SHADER(values, addend, count, cap, factor)
};
} // namespace MRT::EDSL
