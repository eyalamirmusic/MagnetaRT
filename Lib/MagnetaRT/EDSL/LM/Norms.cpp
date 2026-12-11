#include "Norms.h"

#include "Activations.h"

namespace MRT::EDSL
{
LayerNorm::LayerNorm(int laneCount, bool roundOutput, bool mlxOrder)
    : ReducingProgram(laneCount)
    , rounding(roundOutput)
    , mlx(mlxOrder)
{
    rowLength = 0u;
    epsilon = defaultEpsilon;
    compile();
}

void LayerNorm::define()
{
    if (mlx)
    {
        // MLX's threadgroup_sum (layer_norm.metal; rms_norm.metal spells out
        // the same): each SIMD group's simd_sum, written by its lane 0 into a
        // 32-slot scratch SIMD group 0 has zeroed, read back one slot per lane
        // and simd_sum'd again. Ends on a barrier, so the scratch is reusable.
        constexpr auto reads = 8u;

        auto local = localId();
        auto lane = local % (unsigned) simdWidth;
        auto simdGroup = local / (unsigned) simdWidth;
        auto scratch = shared<Float>(simdWidth);
        auto base = groupId() * rowLength;
        auto first = local * reads;
        auto width = toFloat(rowLength);

        // value is summed in place: every thread is left holding the total.
        auto zero = var(0.f);
        auto threadgroupSum = [&](Var<Float>& value)
        {
            value = simdSum(value.get());
            ifThen(simdGroup == 0u, [&] { write(scratch, lane, zero.get()); });
            barrier();
            ifThen(lane == 0u, [&] { write(scratch, simdGroup, value.get()); });
            barrier();
            value = simdSum(scratch[lane]);
            barrier();
        };

        auto valid = [&](unsigned i) { return first + i < rowLength; };
        auto element = [&](unsigned i)
        { return select(valid(i), input[base + select(valid(i), first + i, 0u)], 0.f); };

        auto sum = var(0.f);

        for (auto i = 0u; i < reads; ++i)
            sum = sum.get() + element(i);

        threadgroupSum(sum);
        auto mean = var(divideCorrectlyRounded(sum.get(), width));

        auto squares = var(0.f);

        for (auto i = 0u; i < reads; ++i)
        {
            auto centred = var(select(valid(i), element(i) - mean.get(), 0.f));
            squares = fma(centred.get(), centred.get(), squares.get());
        }

        threadgroupSum(squares);
        auto inverseDeviation = var(rsqrtCorrectlyRounded(divideCorrectlyRounded(squares.get(), width) + epsilon));

        for (auto i = 0u; i < reads; ++i)
            ifThen(valid(i),
                   [&]
                   {
                       auto column = first + i;
                       auto at = base + column;
                       auto normalisedValue = var((input[at] - mean.get()) * inverseDeviation.get());
                       auto y = var(fma(scale[column], normalisedValue.get(), bias[column]));
                       write(output, at, rounding ? roundToBFloat16(y.get()) : y.get());
                   });

        return;
    }

    auto lane = localId();
    auto base = groupId() * rowLength;
    auto width = toFloat(rowLength);

    auto sum = var(0.f);
    auto summing = var(lane);

    loop(summing.get() < rowLength,
         [&]
         {
             sum += input[base + summing.get()];
             summing += lanes;
         });

    auto mean = var(foldSum(sum.get()) / width);

    auto squares = var(0.f);
    auto squaring = var(lane);

    loop(squaring.get() < rowLength,
         [&]
         {
             auto centred = input[base + squaring.get()] - mean.get();
             squares += centred * centred;
             squaring += lanes;
         });

    auto inverseDeviation = var(rsqrt(foldSum(squares.get()) / width + epsilon));
    auto writing = var(lane);

    loop(writing.get() < rowLength,
         [&]
         {
             auto column = writing.get();
             auto at = base + column;
             auto normalisedValue = (input[at] - mean.get()) * inverseDeviation.get();
             auto y = normalisedValue * scale[column] + bias[column];

             write(output, at, rounding ? roundToBFloat16(y) : y);
             writing += lanes;
         });
}

ResidualRMSNorm::ResidualRMSNorm(bool nextNorm, int laneCount)
    : ResidualRMSNorm(Options {.nextNorm = nextNorm, .laneCount = laneCount})
{
}

ResidualRMSNorm::ResidualRMSNorm(Options optionsToUse)
    : ReducingProgram(optionsToUse.laneCount)
    , options(optionsToUse)
    , withNextNorm(optionsToUse.nextNorm || !optionsToUse.addSublayer)
{
    rowLength = 0u;
    epsilon = defaultEpsilon;
    compile();
}

void ResidualRMSNorm::define()
{
    const auto rounding = options.roundToBFloat16;

    auto lane = localId();
    auto base = groupId() * rowLength;
    auto width = toFloat(rowLength);

    // weight * (x * inverseRms), with MLX's two roundings when asked.
    auto scaled = [&](const Float& x, const Float& inverseRms, const Float& w)
    {
        if (!rounding)
            return x * inverseRms * w;

        return roundToBFloat16(w * roundToBFloat16(x * inverseRms));
    };

    if (options.mlxOrder)
    {
        constexpr auto reads = 4u;

        auto local = localId();
        auto lane = local % (unsigned) simdWidth;
        auto simdGroup = local / (unsigned) simdWidth;
        auto scratch = shared<Float>(simdWidth);
        auto first = local * reads;

        // rms_single_row's two-level fold, in place (see LayerNorm's).
        auto zero = var(0.f);
        auto threadgroupSum = [&](Var<Float>& value)
        {
            value = simdSum(value.get());
            ifThen(simdGroup == 0u, [&] { write(scratch, lane, zero.get()); });
            barrier();
            ifThen(lane == 0u, [&] { write(scratch, simdGroup, value.get()); });
            barrier();
            value = simdSum(scratch[lane]);
            barrier();
        };

        auto valid = [&](unsigned i) { return first + i < rowLength; };
        auto at = [&](unsigned i) { return base + select(valid(i), first + i, 0u); };

        // rsqrt(sum / width + epsilon), as precise as MLX's.
        auto inverseRmsOf = [&](Var<Float>& squares)
        {
            threadgroupSum(squares);
            squares = rsqrtCorrectlyRounded(divideCorrectlyRounded(squares.get(), width) + epsilon);
        };

        auto squares = var(0.f);

        if (options.addSublayer)
        {
            for (auto i = 0u; i < reads; ++i)
            {
                auto value = var(select(valid(i), sublayer[at(i)], 0.f));
                squares = fma(value.get(), value.get(), squares.get());
            }

            inverseRmsOf(squares);
            auto updatedSquares = var(0.f);

            for (auto i = 0u; i < reads; ++i)
            {
                auto updated = var(0.f);

                ifThen(valid(i),
                       [&]
                       {
                           auto column = first + i;
                           auto sum = residual[base + column]
                                      + scaled(sublayer[base + column], squares.get(), weight[column]);
                           updated = rounding ? roundToBFloat16(sum) : sum;
                           write(residual, base + column, updated.get());
                       });

                updatedSquares = fma(updated.get(), updated.get(), updatedSquares.get());
            }

            squares = updatedSquares.get();
        }
        else
        {
            for (auto i = 0u; i < reads; ++i)
            {
                auto value = var(select(valid(i), residual[at(i)], 0.f));
                squares = fma(value.get(), value.get(), squares.get());
            }
        }

        if (!withNextNorm)
            return;

        inverseRmsOf(squares);

        for (auto i = 0u; i < reads; ++i)
            ifThen(valid(i),
                   [&]
                   {
                       auto column = first + i;
                       write(normalised,
                             base + column,
                             scaled(residual[base + column], squares.get(), nextWeight[column]));
                   });

        return;
    }

    auto updatedSquares = var(0.f);

    if (options.addSublayer)
    {
        auto squares = var(0.f);
        auto summing = var(lane);

        loop(summing.get() < rowLength,
             [&]
             {
                 auto value = sublayer[base + summing.get()];
                 squares += value * value;
                 summing += lanes;
             });

        auto inverseRms = var(rsqrt(foldSum(squares.get()) / width + epsilon));
        auto updating = var(lane);

        loop(updating.get() < rowLength,
             [&]
             {
                 auto column = updating.get();
                 auto at = base + column;
                 auto sum = residual[at] + scaled(sublayer[at], inverseRms.get(), weight[column]);
                 // A var, not an expression: an expression is evaluated where
                 // it is used, and after the store residual[at] already holds
                 // the sum.
                 auto updated = var(rounding ? roundToBFloat16(sum) : sum);

                 write(residual, at, updated.get());
                 updatedSquares += updated.get() * updated.get();
                 updating += lanes;
             });
    }
    else
    {
        auto summing = var(lane);

        loop(summing.get() < rowLength,
             [&]
             {
                 auto value = residual[base + summing.get()];
                 updatedSquares += value * value;
                 summing += lanes;
             });
    }

    if (!withNextNorm)
        return;

    auto nextInverseRms = var(rsqrt(foldSum(updatedSquares.get()) / width + epsilon));
    auto writing = var(lane);

    loop(writing.get() < rowLength,
         [&]
         {
             auto column = writing.get();
             auto at = base + column;

             write(normalised, at, scaled(residual[at], nextInverseRms.get(), nextWeight[column]));
             writing += lanes;
         });
}
} // namespace MRT::EDSL
