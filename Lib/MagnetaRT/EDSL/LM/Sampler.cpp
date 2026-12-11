#include "Sampler.h"

#include <memory>
#include <vector>

namespace MRT::EDSL
{
namespace
{
constexpr auto lowestFloat = -3.4028234663852886e38f;
} // namespace

Sampler::Sampler()
    : Sampler(Options {})
{
}

Sampler::Sampler(Options optionsToUse)
    : ReducingProgram(optionsToUse.lanes)
    , options(optionsToUse)
{
    logitCount = 0u;
    topK = 0u;
    idOffset = 0u;
    temperature = 1.f;
    tokenIndex = 0u;
    forcing = 0u;
    compile();
}

void Sampler::define()
{
    const auto gumbel = options.mode == Mode::Gumbel;
    const auto perLane = (options.maxLogits + (int) lanes - 1) / (int) lanes;

    auto lane = localId();
    auto row = groupId();
    auto base = row * logitCount;

    auto sumAll = [&](const UInt& value)
    { return foldsInOneSimdGroup() ? simdSum(value) : groupSum(value); };
    auto minAll = [&](const UInt& value)
    { return foldsInOneSimdGroup() ? simdMin(value) : groupMin(value); };

    // A float's bits, reordered so unsigned comparison is float comparison:
    // negatives flipped whole, positives with the sign bit set. Key 0 is
    // below every float's key, which is what a slot past logitCount holds.
    auto orderKey = [&](const Float& x)
    {
        auto bits = asUInt(x);
        return select((bits & 0x80000000u) != 0u, ~bits, bits | 0x80000000u);
    };

    auto indexOf = [&](int e) { return lane + (unsigned) e * lanes; };

    // This lane's logits, read once.
    auto values = std::vector<std::unique_ptr<Var<Float>>>();
    auto keys = std::vector<std::unique_ptr<Var<UInt>>>();

    for (auto e = 0; e < perLane; ++e)
    {
        auto i = indexOf(e);
        auto inside = i < logitCount;
        auto x = logits[base + min(i, logitCount - 1u)];

        values.emplace_back(new Var<Float>(var(select(inside, x, lowestFloat))));
        keys.emplace_back(new Var<UInt>(var(select(inside, orderKey(x), 0u))));
    }

    auto threshold = var(unsignedInteger(0u));

    if (gumbel)
    {
        // Uniform across the group (uniforms only), so every lane reaches
        // every fold inside.
        ifThen(topK > 0u && topK < logitCount,
               [&]
               {
                   // radixBits bits per round: every candidate digit of the
                   // round counted at once (independent folds), then the
                   // largest digit whose count still reaches topK kept —
                   // counts fall as the digit rises, so the last one that
                   // passes wins. Fewer, wider rounds trade compares for a
                   // shorter chain of dependent folds.
                   const auto bits = (unsigned) options.radixBits;
                   const auto digits = 1u << bits;

                   for (auto shift = 32 - (int) bits; shift >= 0; shift -= (int) bits)
                   {
                       auto digit = unsignedInteger(0u);

                       for (auto d = 1u; d < digits; ++d)
                       {
                           auto candidate = threshold.get() | (d << (unsigned) shift);
                           auto count = unsignedInteger(0u);

                           for (auto e = 0; e < perLane; ++e)
                               count = count + select(keys[e]->get() >= candidate, 1u, 0u);

                           digit = select(sumAll(count) >= topK, unsignedInteger(d), digit);
                       }

                       threshold = threshold.get() | (digit << (unsigned) shift);
                   }
               });
    }

    auto best = var(constant(lowestFloat));
    auto bestIndex = var(unsignedInteger(0xffffffffu));

    for (auto e = 0; e < perLane; ++e)
    {
        auto i = indexOf(e);
        auto value = values[e]->get();

        if (gumbel)
        {
            auto kept = select(keys[e]->get() >= threshold.get(), value, maskedLogit);
            auto noisy = kept + temperature * noise[base + min(i, logitCount - 1u)];
            value = select(i < logitCount, noisy, lowestFloat);
        }

        // Ascending index within the lane, so strictly greater keeps the
        // first of a tie.
        ifThen(value > best.get(),
               [&]
               {
                   best = value;
                   bestIndex = i;
               });
    }

    auto peak = foldMax(best.get());
    auto index = minAll(select(best.get() == peak, bestIndex.get(), 0xffffffffu));

    ifThen(lane == 0u,
           [&]
           {
               auto slot = tokenIndex + row;
               auto sampled = index + idOffset;
               auto chosen = var(sampled);

               ifThen(forcing != 0u,
                      [&]
                      {
                          auto forcedId = forced[slot];
                          chosen = select(forcedId != noForcedToken, forcedId, sampled);
                      });

               write(tokens, slot, chosen.get());
           });
}
} // namespace MRT::EDSL
