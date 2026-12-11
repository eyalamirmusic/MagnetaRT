#include "Attention.h"

#include "Activations.h"
#include "QuantizedWeights.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace MRT::EDSL
{
namespace
{
// A masked score: low enough that exp(score - max) is zero against any real
// score, high enough that subtracting a real maximum stays finite.
constexpr auto maskedScore = -3.0e38f;
constexpr auto maskedBelow = -1.0e38f;
} // namespace

SingleQueryAttention::SingleQueryAttention()
    : SingleQueryAttention(Options {})
{
}

SingleQueryAttention::SingleQueryAttention(Options optionsToUse)
    : ReducingProgram(optionsToUse.simdGroups * simdWidth)
    , options(optionsToUse)
{
    headDim = 128u;
    keyCount = 0u;
    queryOffset = 0u;
    keyOffset = 0u;
    keyStride = 0u;
    valueOffset = 0u;
    valueStride = 0u;
    scale = 1.f;
    logitCap = 0.f;
    compile();
}

void SingleQueryAttention::define()
{
    const auto simdGroups = (unsigned) options.simdGroups;
    const auto keysPerStep = (unsigned) options.keysPerStep;
    const auto keysPerRound = simdGroups * keysPerStep;
    const auto quadsPerLane = std::max(1, options.maxHeadDim / (4 * simdWidth));
    const auto lanesPerSimd = (unsigned) simdWidth;

    auto local = localId();
    auto lane = local % lanesPerSimd;
    auto simd = local / lanesPerSimd;
    auto head = groupId();
    auto headBase = head * headDim;
    auto headQuad = headBase / 4u;
    auto quads = headDim / 4u;

    auto scores = shared<Float>(options.maxKeys + 1);
    auto partials = shared<Float>(options.simdGroups * options.maxHeadDim);

    auto zero = constant(0.f);
    auto zero4 = float4(zero, zero, zero, zero);

    // The quads this lane owns: lane, lane + 32, ... — clamped for reading so
    // a lane past the head's width reads inside it, and masked for use.
    auto ownedQuad = [&](int i) { return lane + (unsigned) (i * simdWidth); };
    auto ownsQuad = [&](int i) { return ownedQuad(i) < quads; };
    auto readQuad = [&](int i) { return min(ownedQuad(i), quads - 1u); };

    // 1. The query, scaled per dimension, in registers.
    auto queryQuads = std::vector<std::unique_ptr<Var<eacp::GPU::Float4>>>();

    for (auto i = 0; i < quadsPerLane; ++i)
    {
        auto q = query.read4((queryOffset + headBase) / 4u + readQuad(i));

        if (options.queryScale == QueryScale::PerDim)
            q = q * queryScale.read4(readQuad(i));

        if (options.roundToBFloat16)
            q = roundToBFloat16x4(q);

        queryQuads.emplace_back(new Var<eacp::GPU::Float4>(var(select(ownsQuad(i), q, zero4))));
    }

    // This lane's share of q . k for the key whose quads readKey(quad) reads.
    auto partialScore = [&](auto&& readKey)
    {
        auto total = zero;

        for (auto i = 0; i < quadsPerLane; ++i)
            total = total + select(ownsQuad(i), dot(queryQuads[i]->get(), readKey(readQuad(i))), 0.f);

        return total;
    };

    auto finishScore = [&](const Float& folded)
    {
        auto scaled = folded * scale;
        return select(logitCap > 0.f, softcap(scaled, logitCap), scaled);
    };

    // 2. Scores, keysPerStep keys per SIMD group per round. The round count
    // is uniform (keyCount is a uniform), so every lane reaches every
    // simdSum.
    auto scoring = var(unsignedInteger(0u));

    loop(scoring.get() < keyCount,
         [&]
         {
             // Vars, so every key's loads are issued here, before the first
             // fold below waits on any of them.
             auto partialsOfStep = std::vector<std::unique_ptr<Var<Float>>>();
             auto keysOfStep = std::vector<UInt>();

             for (auto u = 0u; u < keysPerStep; ++u)
             {
                 auto j = scoring.get() + simd * keysPerStep + u;
                 auto row = min(j, keyCount - 1u);
                 auto keyBase = (keyOffset + row * keyStride) / 4u + headQuad;

                 keysOfStep.push_back(j);
                 partialsOfStep.emplace_back(new Var<Float>(var(
                     partialScore([&](const UInt& quad) { return keys.read4(keyBase + quad); }))));
             }

             for (auto u = 0u; u < keysPerStep; ++u)
             {
                 auto j = keysOfStep[u];
                 auto score = finishScore(simdSum(partialsOfStep[u]->get()));
                 auto valid = keyValid[min(j, keyCount - 1u)] != 0.f;

                 ifThen(lane == 0u && j < keyCount,
                        [&] { write(scores, j, select(valid, score, maskedScore)); });
             }

             scoring += keysPerRound;
         });

    if (options.sink)
    {
        auto score = finishScore(simdSum(
            partialScore([&](const UInt& quad) { return sinkKeys.read4(headQuad + quad); })));

        ifThen(local == 0u, [&] { write(scores, keyCount, score); });
    }

    barrier();

    // 3. The softmax's maximum and sum, each SIMD group folding all the
    // scores itself (lane l takes scores l, l + 32, ...): the same answer in
    // every SIMD group, with no threadgroup fold and no barrier.
    auto scored = options.sink ? keyCount + 1u : keyCount + 0u;
    auto lanePeak = var(constant(maskedScore));
    auto peaking = var(lane);

    loop(peaking.get() < scored,
         [&]
         {
             lanePeak = max(lanePeak.get(), scores[peaking.get()]);
             peaking += lanesPerSimd;
         });

    auto peak = var(simdMax(lanePeak.get()));

    auto weightOf = [&](const Float& score)
    { return select(score > maskedBelow, exp(score - peak.get()), 0.f); };

    auto laneTotal = var(0.f);
    auto summing = var(lane);

    loop(summing.get() < scored,
         [&]
         {
             laneTotal += weightOf(scores[summing.get()]);
             summing += lanesPerSimd;
         });

    auto total = var(simdSum(laneTotal.get()));

    // 4. The weighted value rows, each SIMD group over its keys.
    auto accumulated = std::vector<std::unique_ptr<Var<eacp::GPU::Float4>>>();

    for (auto i = 0; i < quadsPerLane; ++i)
        accumulated.emplace_back(new Var<eacp::GPU::Float4>(var(zero4)));

    auto weighting = var(unsignedInteger(0u));

    loop(weighting.get() < keyCount,
         [&]
         {
             for (auto u = 0u; u < keysPerStep; ++u)
             {
                 auto j = weighting.get() + simd * keysPerStep + u;
                 auto row = min(j, keyCount - 1u);
                 auto p = select(j < keyCount, weightOf(scores[row]), 0.f);
                 auto valueBase = (valueOffset + row * valueStride) / 4u + headQuad;

                 // select rather than p * v alone: an empty slot's row may
                 // hold NaN, and 0 * NaN is NaN.
                 for (auto i = 0; i < quadsPerLane; ++i)
                 {
                     auto v = values.read4(valueBase + readQuad(i));
                     *accumulated[i] += select(p > 0.f, p * v, zero4);
                 }
             }

             weighting += keysPerRound;
         });

    if (options.sink)
    {
        auto p = select(simd == 0u, weightOf(scores[keyCount]), 0.f);

        for (auto i = 0; i < quadsPerLane; ++i)
            *accumulated[i] += p * sinkValues.read4(headQuad + readQuad(i));
    }

    auto normaliser = select(total.get() > 0.f, 1.f / total.get(), 0.f);

    auto store = [&](int i, const eacp::GPU::Float4& row)
    {
        ifThen(ownsQuad(i),
               [&]
               {
                   auto normalised = row * normaliser;

                   if (options.roundToBFloat16)
                       normalised = roundToBFloat16x4(normalised);

                   write(output, headQuad + ownedQuad(i), normalised);
               });
    };

    if (simdGroups == 1u)
    {
        for (auto i = 0; i < quadsPerLane; ++i)
            store(i, accumulated[i]->get());

        return;
    }

    // The SIMD groups' partial rows, added through threadgroup memory.
    const auto pitch = (unsigned) options.maxHeadDim;

    for (auto i = 0; i < quadsPerLane; ++i)
    {
        auto at = simd * pitch + (unsigned) (i * 4 * simdWidth) + lane * 4u;
        auto row = accumulated[i]->get();
        write(partials, at, row.x());
        write(partials, at + 1u, row.y());
        write(partials, at + 2u, row.z());
        write(partials, at + 3u, row.w());
    }

    barrier();

    ifThen(simd == 0u,
           [&]
           {
               for (auto i = 0; i < quadsPerLane; ++i)
               {
                   auto sum = var(zero4);

                   for (auto s = 0u; s < simdGroups; ++s)
                   {
                       auto at = s * pitch + (unsigned) (i * 4 * simdWidth) + lane * 4u;
                       sum += float4(partials[at], partials[at + 1u], partials[at + 2u], partials[at + 3u]);
                   }

                   store(i, sum.get());
               }
           });
}

WindowAttention::WindowAttention()
    : WindowAttention(Options {})
{
}

WindowAttention::WindowAttention(Options optionsToUse)
    : ReducingProgram(simdWidth * simdWidth)
    , options(optionsToUse)
{
    width = 0u;
    window = 0u;
    ringSize = 1u;
    newestSlot = 0u;
    available = 0u;
    compile();
}

void WindowAttention::define()
{
    constexpr auto groups = (unsigned) simdWidth; // sdpa_vector's BN
    constexpr auto perLane = 4;                   // D / BD for D = 128
    constexpr auto headWidth = 128u;
    constexpr auto finiteMin = -3.4028234663852886e38f;
    const auto rounds = (options.maxPositions + simdWidth - 1) / simdWidth;
    const auto sinkCount = options.sink ? 1u : 0u;

    auto local = localId();
    auto lane = local % (unsigned) simdWidth;
    auto g = local / (unsigned) simdWidth;
    auto head = groupId();
    auto laneBase = head * headWidth + lane * (unsigned) perLane;
    auto positions = window + sinkCount;

    auto maxScores = shared<Float>((int) groups);
    auto sumScores = shared<Float>((int) groups);
    auto outputs = shared<Float>((int) (groups * groups));

    // The query, scaled per dim and rounded to bf16, as the graph feeds it.
    auto qRaw = query.read4(laneBase / 4u) * queryScale.read4(lane);
    auto q = var(roundToBFloat16x4(qRaw));

    auto maxScore = var(constant(finiteMin));
    auto sumScore = var(0.f);
    auto zero = constant(0.f);
    auto o = var(float4(zero, zero, zero, zero));

    for (auto r = 0; r < rounds; ++r)
    {
        auto p = g + (unsigned) (r * simdWidth);
        auto inside = p < positions;

        // Where position p lives, and whether it holds a frame.
        auto keyRecord = var(unsignedInteger(0u));
        auto fromSink = var(constant(0.f));
        auto use = var(constant(0.f));

        auto fromRing = [&]
        {
            auto age = window - 1u - (p - sinkCount);
            auto slot = (newestSlot + ringSize - (age % ringSize)) % ringSize;
            use = select(age < available, 1.f, 0.f);
            keyRecord = (slot * width + laneBase) / 4u;
        };

        ifThen(inside,
               [&]
               {
                   if (!options.sink)
                   {
                       fromRing();
                       return;
                   }

                   ifThen(
                       p == 0u,
                       [&]
                       {
                           fromSink = 1.f;
                           use = 1.f;
                       },
                       fromRing);
               });

        auto sinkRecord = laneBase / 4u;
        auto k = select(fromSink.get() > 0.f, sinkKeys.read4(sinkRecord), keys.read4(keyRecord.get()));
        auto kv = var(k);

        auto score = var(q.get().x() * kv.get().x());
        score = fma(q.get().y(), kv.get().y(), score.get());
        score = fma(q.get().z(), kv.get().z(), score.get());
        score = fma(q.get().w(), kv.get().w(), score.get());
        auto total = var(simdSum(score.get()));

        ifThen(use.get() > 0.f,
               [&]
               {
                   auto v = var(select(
                       fromSink.get() > 0.f, sinkValues.read4(sinkRecord), values.read4(keyRecord.get())));
                   auto newMax = var(max(maxScore.get(), total.get()));
                   auto factor = var(exp(maxScore.get() - newMax.get()));
                   auto e = var(exp(total.get() - newMax.get()));
                   maxScore = newMax.get();
                   sumScore = fma(sumScore.get(), factor.get(), e.get());
                   auto ov = o.get();
                   auto vv = v.get();
                   o = float4(fma(ov.x(), factor.get(), e.get() * vv.x()),
                              fma(ov.y(), factor.get(), e.get() * vv.y()),
                              fma(ov.z(), factor.get(), e.get() * vv.z()),
                              fma(ov.w(), factor.get(), e.get() * vv.w()));
               });
    }

    ifThen(lane == 0u,
           [&]
           {
               write(maxScores, g, maxScore.get());
               write(sumScores, g, sumScore.get());
           });

    barrier();

    auto groupMaxScore = var(maxScores[lane]);
    auto newMax = var(simdMax(groupMaxScore.get()));
    auto factor = var(exp(groupMaxScore.get() - newMax.get()));
    auto sum = var(simdSum(sumScores[lane] * factor.get()));

    // o / sum, correctly rounded: a reciprocal estimate, then one fma
    // correction of the quotient.
    auto inverse = var(1.f / sum.get());
    auto divide = [&](const Float& numerator)
    {
        auto estimate = numerator * inverse.get();
        auto residual = fma(-estimate, sum.get(), numerator);
        return fma(residual, inverse.get(), estimate);
    };

    auto results = std::vector<std::unique_ptr<Var<Float>>>();
    auto components = std::vector<Float> {o.get().x(), o.get().y(), o.get().z(), o.get().w()};

    for (auto i = 0; i < perLane; ++i)
    {
        write(outputs, lane * groups + g, components[(std::size_t) i]);
        barrier();
        auto combined = var(simdSum(outputs[g * groups + lane] * factor.get()));
        results.emplace_back(
            new Var<Float>(var(select(sum.get() == 0.f, combined.get(), divide(combined.get())))));
        barrier();
    }

    ifThen(lane == 0u,
           [&]
           {
               auto at = head * headWidth + g * (unsigned) perLane;
               write(output, at / 4u, roundToBFloat16x4(float4(results[0]->get(),
                                                                results[1]->get(),
                                                                results[2]->get(),
                                                                results[3]->get())));
           });
}

KVCacheAppend::KVCacheAppend()
{
    width = 0u;
    keyOffset = 0u;
    valueOffset = 0u;
    slot = 0u;
    compile();
}

void KVCacheAppend::define()
{
    auto i = threadId();

    ifThen(i < width,
           [&]
           {
               write(keyCache, slot * width + i, keys[keyOffset + i]);
               write(valueCache, slot * width + i, values[valueOffset + i]);
           });

    ifThen(i == 0u, [&] { write(keyValid, slot, constant(1.f)); });
}

void KVCacheAppend::dispatch(ComputePass& pass, int widthToUse)
{
    width = (unsigned) widthToUse;
    pass.dispatch(*this, widthToUse);
}

namespace
{
float bf16(double value)
{
    return fromBFloat16(toBFloat16((float) value));
}
} // namespace

Vector<float> perDimScaleFactors(const Vector<float>& perDimScale)
{
    constexpr auto inverseSoftplusOfZero = 1.442695041;

    auto factors = Vector<float>();
    factors.resize(perDimScale.size());
    auto base = bf16(inverseSoftplusOfZero / std::sqrt((double) perDimScale.size()));

    for (auto d = 0; d < perDimScale.size(); ++d)
    {
        auto p = (double) bf16(perDimScale[d]);
        auto softplus = bf16(p > 30.0 ? p : std::log1p(std::exp(p)));
        factors[d] = bf16((double) base * softplus);
    }

    return factors;
}

Vector<float> sinkKeysForScaledQuery(const Vector<float>& sinkKey,
                                     const Vector<float>& scaleVector)
{
    auto keys = Vector<float>();
    keys.resize(sinkKey.size());

    for (auto i = 0; i < sinkKey.size(); ++i)
        keys[i] = bf16((double) sinkKey[i] / scaleVector[i % scaleVector.size()]);

    return keys;
}
} // namespace MRT::EDSL
