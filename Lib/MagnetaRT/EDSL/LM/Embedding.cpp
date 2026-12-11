#include "Embedding.h"

#include "Activations.h"

#include <memory>
#include <vector>

namespace MRT::EDSL
{
EmbeddingSum::EmbeddingSum(Weights weightsToUse, bool roundDequantized)
    : EmbeddingSum(Options {.weights = weightsToUse, .roundDequantized = roundDequantized})
{
}

EmbeddingSum::EmbeddingSum(Options optionsToUse)
    : options(optionsToUse)
    , storage(optionsToUse.weights)
    , rounding(optionsToUse.roundDequantized)
{
    dimension = 0u;
    tokenCount = 0u;
    idBase = 0u;
    idStride = 0u;
    accumulate = 0u;
    factor = 1.f;
    idsOffset = 0u;
    compile();
}

void EmbeddingSum::define()
{
    auto quad = threadId();
    auto column = quad * 4u;

    ifThen(column < dimension,
           [&]
           {
               auto zero = constant(0.f);
               auto zero4 = float4(zero, zero, zero, zero);

               // Token n's row, four dims of it.
               auto rowOf = [&](const UInt& n) -> eacp::GPU::Float4
               {
                   auto id = idBase + ids[idsOffset + n] + n * idStride;
                   auto element = id * dimension + column;

                   if (storage == Weights::BFloat16)
                       return table.readBFloat16x4(element / 4u);

                   auto q = table.readUInt8x4(element / 4u);
                   auto group = element / 64u;
                   auto w = scales.readBFloat16(group) * q + biases.readBFloat16(group);

                   return rounding ? roundToBFloat16x4(w) : w;
               };

               auto sum = var(zero4);

               if (options.summation == Summation::Float32)
               {
                   auto token = var(0u);

                   loop(token.get() < tokenCount,
                        [&]
                        {
                            sum += rowOf(token.get());
                            token += 1u;
                        });
               }
               else
               {
                   constexpr auto partialCount = 8;
                   auto partials = std::vector<std::unique_ptr<Var<eacp::GPU::Float4>>>();

                   for (auto p = 0; p < partialCount; ++p)
                   {
                       auto n = unsignedInteger((unsigned) p);
                       partials.emplace_back(new Var<eacp::GPU::Float4>(var(zero4)));

                       ifThen(n < tokenCount, [&] { *partials.back() = rowOf(n); });
                   }

                   for (auto p = partialCount; p < 2 * partialCount; ++p)
                   {
                       auto n = unsignedInteger((unsigned) p);
                       auto& partial = *partials[p % partialCount];

                       ifThen(n < tokenCount,
                              [&] { partial = roundToBFloat16x4(partial.get() + rowOf(n)); });
                   }

                   sum = partials[0]->get();

                   for (auto p = 1; p < partialCount; ++p)
                       sum = roundToBFloat16x4(sum.get() + partials[p]->get());
               }

               auto scaled = sum.get() * factor;
               auto gathered = var(options.roundOutput ? roundToBFloat16x4(scaled) : scaled);

               // A branch rather than previous * 0: an output not yet written
               // may hold NaN.
               ifThen(
                   accumulate != 0u,
                   [&] { write(output, quad, output.read4(quad) + gathered.get()); },
                   [&] { write(output, quad, gathered.get()); });
           });
}

void EmbeddingSum::dispatch(ComputePass& pass, int dimensionToUse, int tokenCountToUse)
{
    dimension = (unsigned) dimensionToUse;
    tokenCount = (unsigned) tokenCountToUse;
    pass.dispatch(*this, dimensionToUse / 4);
}
} // namespace MRT::EDSL
