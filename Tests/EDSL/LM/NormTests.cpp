#include "Harness.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
// Rows with an offset and a scale of their own, so a LayerNorm that skipped
// centring, or reused one row's statistics, fails.
Vector<float> offsetRows(int rowCount, int rowLength, unsigned seed)
{
    auto values = spreadValues(rowCount * rowLength, seed, 2.f);

    for (auto row = 0; row < rowCount; ++row)
        for (auto i = 0; i < rowLength; ++i)
            values[row * rowLength + i] =
                values[row * rowLength + i] * (float) (row + 1) + 3.f * (float) (row - 1);

    return values;
}

void checkLayerNorm(int lanes, int rowCount, int rowLength)
{
    const auto input = offsetRows(rowCount, rowLength, 81u);
    const auto scale = spreadValues(rowLength, 82u, 1.5f);
    const auto bias = spreadValues(rowLength, 83u, 0.5f);
    const auto epsilon = 1e-6;

    auto expected = Vector<double>();

    for (auto row = 0; row < rowCount; ++row)
    {
        auto mean = 0.0;

        for (auto i = 0; i < rowLength; ++i)
            mean += input[row * rowLength + i];

        mean /= rowLength;
        auto variance = 0.0;

        for (auto i = 0; i < rowLength; ++i)
        {
            auto centred = input[row * rowLength + i] - mean;
            variance += centred * centred;
        }

        variance /= rowLength;
        auto inverse = 1.0 / std::sqrt(variance + epsilon);

        for (auto i = 0; i < rowLength; ++i)
            expected.push_back((input[row * rowLength + i] - mean) * inverse * scale[i]
                               + bias[i]);
    }

    auto kernel = LayerNorm {lanes};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.input, input);
            run.in(kernel.scale, scale);
            run.in(kernel.bias, bias);
            auto output = run.out(kernel.output, filledWith(rowCount * rowLength, 0.f));

            kernel.rowLength = (unsigned) rowLength;
            run.dispatch(kernel, rowCount * (int) kernel.lanes);

            allClose(run.floatsOf(output), expected, 1e-4, run.name());
        });
}

void checkResidualRMSNorm(bool nextNorm, int lanes, int rowCount, int rowLength)
{
    const auto sublayer = offsetRows(rowCount, rowLength, 91u);
    const auto residual = spreadValues(rowCount * rowLength, 92u, 4.f);
    const auto weight = spreadValues(rowLength, 93u, 1.5f);
    const auto nextWeight = spreadValues(rowLength, 94u, 1.5f);
    const auto epsilon = 1e-6;

    auto expectedResidual = Vector<double>();
    auto expectedNormalised = Vector<double>();

    for (auto row = 0; row < rowCount; ++row)
    {
        auto squares = 0.0;

        for (auto i = 0; i < rowLength; ++i)
            squares += (double) sublayer[row * rowLength + i] * sublayer[row * rowLength + i];

        auto inverse = 1.0 / std::sqrt(squares / rowLength + epsilon);
        auto updated = Vector<double>();
        auto updatedSquares = 0.0;

        for (auto i = 0; i < rowLength; ++i)
        {
            auto value = residual[row * rowLength + i]
                         + sublayer[row * rowLength + i] * inverse * weight[i];
            updated.push_back(value);
            updatedSquares += value * value;
            expectedResidual.push_back(value);
        }

        auto nextInverse = 1.0 / std::sqrt(updatedSquares / rowLength + epsilon);

        for (auto i = 0; i < rowLength; ++i)
            expectedNormalised.push_back(nextNorm ? updated[i] * nextInverse * nextWeight[i]
                                                  : 0.0);
    }

    auto kernel = ResidualRMSNorm {nextNorm, lanes};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.sublayer, sublayer);
            run.in(kernel.weight, weight);

            if (nextNorm)
                run.in(kernel.nextWeight, nextWeight);

            auto updated = run.out(kernel.residual, residual);
            auto normalised =
                run.out(kernel.normalised, filledWith(rowCount * rowLength, 0.f));

            kernel.rowLength = (unsigned) rowLength;
            run.dispatch(kernel, rowCount * (int) kernel.lanes);

            allClose(run.floatsOf(updated), expectedResidual, 1e-4, run.name());
            allClose(run.floatsOf(normalised), expectedNormalised, 1e-4, run.name());
        });
}
} // namespace

auto tLayerNorm = test("EDSL/LM/Norms/layerNorm") = []
{
    for (const auto lanes: {32, 256})
        for (const auto length: {37, 768, 1024})
            checkLayerNorm(lanes, 3, length);
};

// MLX's bf16 roundings: bf16(w * bf16(x * inverseRms)) for each norm and a
// rounded residual sum (f32 statistics), and the normalise-only form that
// starts a stack; LayerNorm's rounded output. The f32 statistics can put a
// value on the other side of a bf16 rounding boundary than the double
// reference does, so one bf16 ulp is allowed.
auto tNormRounding = test("EDSL/LM/Norms/bfloat16Rounding") = []
{
    constexpr auto rowLength = 1024;
    const auto round = [](double v) { return (double) fromBFloat16(toBFloat16((float) v)); };
    auto bf16Values = [&](int count, unsigned seed, float range)
    {
        auto values = spreadValues(count, seed, range);

        for (auto& v: values)
            v = (float) round(v);

        return values;
    };

    const auto sublayer = bf16Values(rowLength, 111u, 3.f);
    const auto residual = bf16Values(rowLength, 112u, 20.f);
    const auto weight = bf16Values(rowLength, 113u, 1.5f);
    const auto nextWeight = bf16Values(rowLength, 114u, 1.5f);
    const auto inverseRms = [&](const Vector<double>& x)
    {
        auto squares = 0.0;

        for (auto v: x)
            squares += v * v;

        return 1.0 / std::sqrt(squares / rowLength + 1e-6);
    };
    const auto toDoubles = [](const Vector<float>& x)
    {
        auto out = Vector<double>();

        for (auto v: x)
            out.push_back(v);

        return out;
    };

    for (const auto addSublayer: {true, false})
    {
        auto updated = toDoubles(residual);

        if (addSublayer)
        {
            auto inverse = inverseRms(toDoubles(sublayer));

            for (auto i = 0; i < rowLength; ++i)
                updated[i] = round(updated[i] + round(weight[i] * round(sublayer[i] * inverse)));
        }

        auto nextInverse = inverseRms(updated);
        auto normalised = Vector<double>();

        for (auto i = 0; i < rowLength; ++i)
            normalised.push_back(round(nextWeight[i] * round(updated[i] * nextInverse)));

        for (const auto mlxOrder: {false, true})
        {
            auto kernel = ResidualRMSNorm {
                {.roundToBFloat16 = true, .addSublayer = addSublayer, .mlxOrder = mlxOrder}};

            forEachBackend(
                [&](bool onDevice)
                {
                    auto run = KernelRun {onDevice};
                    run.in(kernel.sublayer, sublayer);
                    run.in(kernel.weight, weight);
                    run.in(kernel.nextWeight, nextWeight);
                    auto residualOut = run.out(kernel.residual, residual);
                    auto normalisedOut = run.out(kernel.normalised, filledWith(rowLength, 0.f));

                    kernel.rowLength = (unsigned) rowLength;
                    run.dispatch(kernel, (int) kernel.lanes);

                    allClose(run.floatsOf(residualOut), updated, 1.0 / 128.0, run.name());
                    allClose(run.floatsOf(normalisedOut), normalised, 1.0 / 128.0, run.name());
                });
        }
    }

    // LayerNorm with its output rounded.
    auto mean = 0.0;

    for (auto v: residual)
        mean += v;

    mean /= rowLength;
    auto variance = 0.0;

    for (auto v: residual)
        variance += (v - mean) * (v - mean);

    auto inverse = 1.0 / std::sqrt(variance / rowLength + 1e-6);
    auto expected = Vector<double>();

    for (auto i = 0; i < rowLength; ++i)
        expected.push_back(round((residual[i] - mean) * inverse * weight[i] + nextWeight[i]));

    for (const auto mlxOrder: {false, true})
    {
        auto layerNorm = LayerNorm {256, true, mlxOrder};

        forEachBackend(
            [&](bool onDevice)
            {
                auto run = KernelRun {onDevice};
                run.in(layerNorm.input, residual);
                run.in(layerNorm.scale, weight);
                run.in(layerNorm.bias, nextWeight);
                auto output = run.out(layerNorm.output, filledWith(rowLength, 0.f));

                layerNorm.rowLength = (unsigned) rowLength;
                run.dispatch(layerNorm, (int) layerNorm.lanes);

                allClose(run.floatsOf(output), expected, 1.0 / 128.0, run.name());
            });
    }
};

auto tResidualRMSNorm = test("EDSL/LM/Norms/residualRmsNorm") = []
{
    for (const auto lanes: {32, 256})
        for (const auto length: {37, 1024})
        {
            checkResidualRMSNorm(true, lanes, 3, length);
            checkResidualRMSNorm(false, lanes, 2, length);
        }
};
