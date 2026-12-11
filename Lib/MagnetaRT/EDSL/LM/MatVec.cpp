#include "MatVec.h"

#include "Activations.h"

#include <memory>
#include <vector>

namespace MRT::EDSL
{
MatVec::MatVec()
    : MatVec(Options {})
{
}

MatVec::MatVec(Options optionsToUse)
    : ComputeProgram({optionsToUse.simdGroups * simdWidth})
    , options(optionsToUse)
    , rowsPerGroup(optionsToUse.simdGroups * optionsToUse.rowsPerSimdGroup)
{
    columns = 0u;
    rowStart = 0u;
    rowCount = 0u;
    inputCount = 1u;
    outputOffset = 0u;
    outputStride = 0u;
    cap = 30.f;
    compile();
}

int MatVec::threadCount(int rowCountToUse, int inputCountToUse) const
{
    auto groupsPerInput = (rowCountToUse + rowsPerGroup - 1) / rowsPerGroup;
    return groupsPerInput * inputCountToUse * options.simdGroups * simdWidth;
}

void MatVec::dispatch(ComputePass& pass, int rowCountToUse, int inputCountToUse)
{
    rowCount = (unsigned) rowCountToUse;
    inputCount = (unsigned) inputCountToUse;
    pass.dispatch(*this, threadCount(rowCountToUse, inputCountToUse));
}

void MatVec::define()
{
    const auto rowsPerSimd = options.rowsPerSimdGroup;
    const auto affine = options.weights == Weights::Affine8;

    const auto mlxOrder = affine && options.mlxOrder;

    // Bytes per lane per step: one 16-byte record, which is 16 int8 weights
    // or 8 bf16 ones; MLX's order takes 8 int8 weights.
    const auto recordWidth = mlxOrder ? 8u : (affine ? 16u : 8u);
    const auto stepWidth = recordWidth * (unsigned) simdWidth;

    auto local = localId();
    auto lane = local % (unsigned) simdWidth;
    auto simd = local / (unsigned) simdWidth;

    auto groupsPerInput = (rowCount + (unsigned) (rowsPerGroup - 1)) / (unsigned) rowsPerGroup;
    auto group = groupId();
    auto inputRow = min(group / groupsPerInput, inputCount - 1u);
    auto firstRow =
        (group % groupsPerInput) * (unsigned) rowsPerGroup + simd * (unsigned) rowsPerSimd;
    auto inputBase = inputRow * columns;

    // The weight row each slot reads, clamped into [0, rowCount) so the tail
    // of the last group stays inside W; its store is what is guarded.
    auto weightRow = [&](int slot)
    { return rowStart + min(firstRow + (unsigned) slot, rowCount - 1u); };

    auto totals = std::vector<std::unique_ptr<Var<Float>>>();

    for (auto slot = 0; slot < rowsPerSimd; ++slot)
        totals.emplace_back(new Var<Float>(var(0.f)));

    auto step = var(lane * recordWidth);

    loop(step.get() < columns,
         [&]
         {
             auto at = step.get();
             auto inputRecord = (inputBase + at) / 4u;

             if (mlxOrder)
             {
                 auto x0 = var(input.read4(inputRecord));
                 auto x1 = var(input.read4(inputRecord + 1u));
                 auto xs = std::vector<Float> {x0.get().x(),
                                               x0.get().y(),
                                               x0.get().z(),
                                               x0.get().w(),
                                               x1.get().x(),
                                               x1.get().y(),
                                               x1.get().z(),
                                               x1.get().w()};
                 auto inputSum = var(xs[0]);

                 for (auto i = 1; i < 8; ++i)
                     inputSum = inputSum.get() + xs[(std::size_t) i];

                 for (auto slot = 0; slot < rowsPerSimd; ++slot)
                 {
                     auto element = weightRow(slot) * columns + at;
                     auto q0 = weights.readUInt8x4(element / 4u);
                     auto q1 = weights.readUInt8x4(element / 4u + 1u);
                     auto qs = std::vector<Float> {
                         q0.x(), q0.y(), q0.z(), q0.w(), q1.x(), q1.y(), q1.z(), q1.w()};
                     auto groupIndex = element / 64u;
                     auto scale = scales.readBFloat16(groupIndex);
                     auto offset = biases.readBFloat16(groupIndex);
                     auto dotted = var(xs[0] * qs[0]);

                     // Explicit fmas: what MLX's kernel compiles to (accum
                     // += x * w contracted, and scale * accum + sum * bias
                     // as fma(scale, accum, sum * bias)), and a chain fast
                     // math cannot reassociate.
                     for (auto i = 1; i < 8; ++i)
                         dotted = fma(xs[(std::size_t) i], qs[(std::size_t) i], dotted.get());

                     *totals[slot] += fma(scale, dotted.get(), inputSum.get() * offset);
                 }
             }
             else if (affine)
             {
                 auto x0 = input.read4(inputRecord);
                 auto x1 = input.read4(inputRecord + 1u);
                 auto x2 = input.read4(inputRecord + 2u);
                 auto x3 = input.read4(inputRecord + 3u);
                 auto quad = x0 + x1 + x2 + x3;
                 auto inputSum = quad.x() + quad.y() + quad.z() + quad.w();

                 for (auto slot = 0; slot < rowsPerSimd; ++slot)
                 {
                     auto element = weightRow(slot) * columns + at;
                     auto q = weights.readUInt8x16(element / 16u);
                     auto groupIndex = element / 64u;
                     auto scale = scales.readBFloat16(groupIndex);
                     auto offset = biases.readBFloat16(groupIndex);
                     auto dotted =
                         dot(q.a, x0) + dot(q.b, x1) + dot(q.c, x2) + dot(q.d, x3);

                     *totals[slot] += scale * dotted + offset * inputSum;
                 }
             }
             else
             {
                 auto x0 = input.read4(inputRecord);
                 auto x1 = input.read4(inputRecord + 1u);

                 for (auto slot = 0; slot < rowsPerSimd; ++slot)
                 {
                     auto element = weightRow(slot) * columns + at;
                     auto record = weights.read4(element / 8u);
                     auto w01 = unpackBFloat16x2(asUInt(record.x()));
                     auto w23 = unpackBFloat16x2(asUInt(record.y()));
                     auto w45 = unpackBFloat16x2(asUInt(record.z()));
                     auto w67 = unpackBFloat16x2(asUInt(record.w()));

                     *totals[slot] += dot(float4(w01, w23), x0) + dot(float4(w45, w67), x1);
                 }
             }

             step += stepWidth;
         });

    auto stride = select(outputStride == 0u, rowCount, outputStride);

    for (auto slot = 0; slot < rowsPerSimd; ++slot)
    {
        auto total = simdSum(totals[slot]->get());
        auto row = firstRow + (unsigned) slot;

        ifThen(lane == (unsigned) slot && row < rowCount,
               [&]
               {
                   const auto rounding = options.roundToBFloat16;
                   auto value = rounding ? roundToBFloat16(total) : total;

                   if (options.bias)
                   {
                       value = value + bias[weightRow(slot)];

                       if (rounding)
                           value = roundToBFloat16(value);
                   }

                   if (options.activation == Activation::GeluTanh)
                       value = rounding ? geluTanhBFloat16(value) : geluTanh(value);
                   else if (options.activation == Activation::Softcap)
                       value = rounding ? softcapBFloat16(value, cap) : softcap(value, cap);

                   write(output, outputOffset + inputRow * stride + row, value);
               });
    }
}
} // namespace MRT::EDSL
