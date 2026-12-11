#include "Common.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Scale = RMSNorm::Scale;

// The reference, in double so that what it disagrees with the kernel about is
// the kernel and not the CPU's own float rounding.
Vector<float> rmsNormReference(const Vector<float>& input,
                               const Vector<float>& weight,
                               int rowCount,
                               int rowLength,
                               Scale scale,
                               float epsilon = RMSNorm::defaultEpsilon)
{
    auto expected = sized(rowCount * rowLength);

    for (auto row = 0; row < rowCount; ++row)
    {
        auto base = row * rowLength;
        auto squares = 0.0;

        for (auto i = 0; i < rowLength; ++i)
            squares += (double) input[base + i] * input[base + i];

        auto inverseRms = 1.0 / std::sqrt(squares / rowLength + epsilon);

        for (auto i = 0; i < rowLength; ++i)
        {
            auto gain = scale == Scale::OnePlusWeight ? 1.0 + weight[i]
                                                      : (double) weight[i];
            expected[base + i] = (float) (input[base + i] * inverseRms * gain);
        }
    }

    return expected;
}

// Every row with statistics of its own, so a kernel that normalised the whole
// buffer at once, or reused one row's scale for the next, would not survive.
Vector<float> rowsWithDifferentScales(int rowCount, int rowLength)
{
    auto values = spreadValues(rowCount * rowLength, 20261210u, 4.f);

    for (auto row = 0; row < rowCount; ++row)
        for (auto i = 0; i < rowLength; ++i)
            values[row * rowLength + i] *= (float) (row + 1) * 0.75f;

    return values;
}

Vector<float> runOnGpu(RMSNorm& kernel,
                       const Vector<float>& input,
                       const Vector<float>& weight,
                       int rowCount,
                       int rowLength)
{
    auto inputBuffer = storageOf(input);
    auto weightBuffer = storageOf(weight);
    auto output = outputFor(rowCount * rowLength);

    kernel.input = inputBuffer;
    kernel.weight = weightBuffer;
    kernel.output = output;
    kernel.rowLength = (unsigned) rowLength;
    kernel.prepare();
    check(kernel.isValid(), "gpu: the pipeline built");

    auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        kernel.dispatchRows(pass, rowCount);
    }

    commands.commit();
    return readBack(output, rowCount * rowLength);
}

// The same dispatch through eacp's CPU interpreter: no device needed, so this
// half runs on every CI lane, GPU or not.
Vector<float> runOnCpu(RMSNorm& kernel,
                       const Vector<float>& input,
                       const Vector<float>& weight,
                       int rowCount,
                       int rowLength)
{
    auto output = sized(rowCount * rowLength);
    kernel.rowLength = (unsigned) rowLength;

    auto executor = eacp::GPU::CpuCompute::Executor {kernel};
    check(executor.isValid(), "cpu: " + executor.reason());

    if (!executor.isValid())
        return output;

    auto bindings = eacp::GPU::CpuCompute::Bindings {};
    check(bindings.set(kernel.input, spanOf(input)));
    check(bindings.set(kernel.weight, spanOf(weight)));
    check(bindings.set(kernel.output, spanOf(output)));

    check(executor.dispatch(bindings, rowCount * (int) kernel.lanes),
          "cpu: the dispatch ran");
    return output;
}

// The reduction is up to 1024 float32 squares against a double sum, so the
// scale carries the accumulation's error and the store multiplies it through.
constexpr auto tolerance = 1e-4;

constexpr auto rowCount = 5;

// Not a multiple of any group, so a lane's strided share of the row is ragged
// and a walk that rounded up runs past the row.
constexpr auto raggedLength = 37;

// The Magenta RT depthformer's model width.
constexpr auto modelWidth = 1024;

void checkClose(const Vector<float>& result,
                const Vector<float>& expected,
                const char* backend)
{
    check(result.size() == expected.size(), backend);

    auto agreeing = 0;

    for (auto i = 0; i < result.size() && i < expected.size(); ++i)
        if (isClose(result[i], expected[i], tolerance))
            ++agreeing;

    check(agreeing == expected.size(), backend);
}

void checkBothBackends(Scale scale, int lanes, int length)
{
    auto input = rowsWithDifferentScales(rowCount, length);
    auto weight = spreadValues(length, 11u, 1.5f);
    auto expected = rmsNormReference(input, weight, rowCount, length, scale);

    auto kernel = RMSNorm {scale, lanes};
    checkClose(runOnCpu(kernel, input, weight, rowCount, length), expected, "cpu");

    if (hasDevice())
        checkClose(
            runOnGpu(kernel, input, weight, rowCount, length), expected, "gpu");
}
} // namespace

// T5's form, which is Magenta RT's: x * rsqrt(mean(x^2) + eps) * w.
auto tMatchesReference = test("EDSL/RMSNorm/matchesReference") = []
{
    for (const auto length: {raggedLength, 200, modelWidth})
        checkBothBackends(Scale::Weight, RMSNorm::groupWidth, length);
};

// Gemma's form, x * rsqrt(mean(x^2) + eps) * (1 + w), as a separate shader.
auto tOnePlusWeight = test("EDSL/RMSNorm/onePlusWeight") = []
{
    for (const auto length: {raggedLength, modelWidth})
        checkBothBackends(Scale::OnePlusWeight, RMSNorm::groupWidth, length);
};

// A group of one SIMD group folds through simdSum, a wider one through
// groupSum; both must give the scalar reference, including groups wider than
// the row so some lanes contribute nothing but still reach the fold.
auto tLaneCounts = test("EDSL/RMSNorm/laneCounts") = []
{
    for (const auto lanes: {32, 128, 256})
        for (const auto length: {raggedLength, modelWidth})
            checkBothBackends(Scale::Weight, lanes, length);
};

// A row of zeroes: epsilon is the only thing between rsqrt and a division by
// zero. The answer is zero, finitely.
auto tZeroRowStaysFinite = test("EDSL/RMSNorm/zeroRowStaysFinite") = []
{
    constexpr auto length = 32;

    auto input = filledWith(length, 0.f);
    auto weight = spreadValues(length, 33u, 2.f);
    auto kernel = RMSNorm {};

    auto checkZero = [&](const Vector<float>& result)
    {
        for (auto i = 0; i < length; ++i)
            check(std::isfinite(result[i]) && result[i] == 0.f);
    };

    checkZero(runOnCpu(kernel, input, weight, 1, length));

    if (hasDevice())
        checkZero(runOnGpu(kernel, input, weight, 1, length));
};

// One compiled pipeline, two widths in one pass: a kernel that had baked the
// row length in gets the second dispatch wrong.
auto tOneProgramTwoWidths = test("EDSL/RMSNorm/oneProgramTwoWidths") = []
{
    if (!hasDevice())
        return;

    auto& device = eacp::GPU::Device::shared();

    auto narrow = rowsWithDifferentScales(rowCount, raggedLength);
    auto wide = rowsWithDifferentScales(rowCount, modelWidth);
    auto narrowWeight = spreadValues(raggedLength, 55u, 1.25f);
    auto wideWeight = spreadValues(modelWidth, 77u, 1.25f);

    auto narrowInput = storageOf(narrow);
    auto wideInput = storageOf(wide);
    auto narrowWeightBuffer = storageOf(narrowWeight);
    auto wideWeightBuffer = storageOf(wideWeight);
    auto narrowOutput = outputFor(rowCount * raggedLength);
    auto wideOutput = outputFor(rowCount * modelWidth);

    auto kernel = RMSNorm {};
    kernel.prepare();
    check(kernel.isValid());

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute();

        kernel.input = narrowInput;
        kernel.weight = narrowWeightBuffer;
        kernel.output = narrowOutput;
        kernel.rowLength = (unsigned) raggedLength;
        kernel.dispatchRows(pass, rowCount);

        kernel.input = wideInput;
        kernel.weight = wideWeightBuffer;
        kernel.output = wideOutput;
        kernel.rowLength = (unsigned) modelWidth;
        kernel.dispatchRows(pass, rowCount);
    }

    commands.commit();

    checkClose(readBack(narrowOutput, rowCount * raggedLength),
               rmsNormReference(
                   narrow, narrowWeight, rowCount, raggedLength, Scale::Weight),
               "gpu narrow");

    checkClose(
        readBack(wideOutput, rowCount * modelWidth),
        rmsNormReference(wide, wideWeight, rowCount, modelWidth, Scale::Weight),
        "gpu wide");
};
