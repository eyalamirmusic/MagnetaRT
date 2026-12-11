#include "CodecTestSupport.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
// Values across ELU's whole range: deep negative (where exp(x) - 1 is -1 to
// within a rounding), around zero (where exp(x) - 1 cancels), and large
// positive (where the discarded branch would overflow without the clamp).
Vector<float> eluInputs()
{
    auto values = spreadValues(997, 77u, 6.f);
    values.add({0.f, -0.f, 1e-7f, -1e-7f, -1e-3f, 1e-3f, 88.f, 200.f, -200.f, 1e30f});
    return values;
}

Vector<float> runEluOnCpu(Elu& kernel, const Vector<float>& input)
{
    auto output = sized(input.size());
    auto executor = eacp::GPU::CpuCompute::Executor {kernel};
    auto bindings = eacp::GPU::CpuCompute::Bindings {};

    check(bindings.set(kernel.input, spanOf(input)));
    check(bindings.set(kernel.output, spanOf(output)));
    check(executor.dispatch(bindings, input.size()), "cpu: the dispatch ran");
    return output;
}

Vector<float> runEluOnGpu(Elu& kernel, const Vector<float>& input)
{
    auto inputBuffer = storageOf(input);
    auto output = outputFor(input.size());

    kernel.input = inputBuffer;
    kernel.output = output;
    kernel.prepare();
    check(kernel.isValid());

    auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        kernel.dispatch(pass, input.size());
    }

    commands.commit();
    return readBack(output, input.size());
}

Vector<double> eluExpected(const Vector<float>& input)
{
    auto expected = zeroesDouble(input.size());

    for (auto i = 0; i < input.size(); ++i)
        expected[i] = eluReference(input[i]);

    return expected;
}

// exp(x) - 1 in float32 against expm1 in double: the cancellation near zero
// costs an absolute error of a few float32 ulps of 1, which is what MLX's own
// exp(x) - 1 has too, so the tolerance is absolute there.
constexpr auto eluTolerance = 3e-7;
} // namespace

auto tElu = test("EDSL/Codec/Elu/matchesReference") = []
{
    auto input = eluInputs();
    auto expected = eluExpected(input);
    auto kernel = Elu {};

    check(allClose(runEluOnCpu(kernel, input), expected, eluTolerance, "cpu"));

    if (hasDevice())
        check(allClose(runEluOnGpu(kernel, input), expected, eluTolerance, "gpu"));
};

namespace
{
Vector<float> upsampleReference(const Vector<float>& input,
                                int batch,
                                int time,
                                int freq,
                                int channels,
                                int rt,
                                int rf)
{
    auto expected = sized(batch * time * rt * freq * rf * channels);
    auto at = 0;

    for (auto b = 0; b < batch; ++b)
        for (auto t = 0; t < time * rt; ++t)
            for (auto f = 0; f < freq * rf; ++f)
                for (auto c = 0; c < channels; ++c)
                    expected[at++] =
                        input[((b * time + t / rt) * freq + f / rf) * channels + c];

    return expected;
}
} // namespace

// mx.repeat along time, then along frequency: a copy, so bit-exact.
auto tUpsample = test("EDSL/Codec/Upsample2d/nearest") = []
{
    struct Case
    {
        int batch, time, freq, channels, rt, rf;
    };

    for (const auto& c: {Case {2, 3, 5, 7, 2, 1},
                         Case {1, 2, 5, 9, 2, 2},
                         Case {2, 4, 40, 3, 1, 3},
                         Case {1, 1, 1, 1, 1, 1}})
    {
        auto input = spreadValues(c.batch * c.time * c.freq * c.channels, 31u, 3.f);
        auto expected =
            upsampleReference(input, c.batch, c.time, c.freq, c.channels, c.rt, c.rf);
        auto kernel = Upsample2d {};
        kernel.setShape(c.time, c.freq, c.channels, c.rt, c.rf);
        auto count = kernel.outputCount(c.batch);
        check(count == expected.size());

        {
            auto output = sized(count);
            auto executor = eacp::GPU::CpuCompute::Executor {kernel};
            auto bindings = eacp::GPU::CpuCompute::Bindings {};
            check(bindings.set(kernel.input, spanOf(input)));
            check(bindings.set(kernel.output, spanOf(output)));
            check(executor.dispatch(bindings, count));
            check(exactlyEqual(output, expected), "cpu");
        }

        if (hasDevice())
        {
            auto inputBuffer = storageOf(input);
            auto output = outputFor(count);
            kernel.input = inputBuffer;
            kernel.output = output;
            kernel.prepare();
            check(kernel.isValid());

            auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

            {
                auto pass = commands.beginCompute();
                kernel.dispatch(pass, c.batch, c.time, c.freq, c.channels, c.rt, c.rf);
            }

            commands.commit();
            check(exactlyEqual(readBack(output, count), expected), "gpu");
        }
    }
};

namespace
{
struct RvqCase
{
    int frames;
    int levels;      // used
    int codeStride;  // codes per frame in the buffer
    int tableLevels; // levels the table holds
    int codebookSize;
    int dimension;
    bool uniqueCodes;
};

// The reference sums left to right in float, as modeling.py does, so the
// kernel's result is expected bit for bit.
Vector<float> rvqReference(const Vector<std::uint32_t>& codes,
                           const Vector<float>& table,
                           const RvqCase& c)
{
    auto expected = sized(c.frames * c.dimension);

    for (auto t = 0; t < c.frames; ++t)
        for (auto d = 0; d < c.dimension; ++d)
        {
            auto total = 0.f;

            for (auto l = 0; l < c.levels; ++l)
            {
                auto code = codes[t * c.codeStride + l] % (std::uint32_t) c.codebookSize;
                total += table[((std::size_t) l * c.codebookSize + code) * c.dimension + d];
            }

            expected[t * c.dimension + d] = total;
        }

    return expected;
}

Vector<std::uint32_t> rvqCodes(const RvqCase& c, unsigned seed)
{
    auto engine = std::mt19937 {seed};
    auto codes = Vector<std::uint32_t>();
    codes.resize(c.frames * c.codeStride);

    for (auto t = 0; t < c.frames; ++t)
        for (auto l = 0; l < c.codeStride; ++l)
        {
            auto code = engine() % (std::uint32_t) c.codebookSize;
            codes[t * c.codeStride + l] =
                code + (c.uniqueCodes ? (std::uint32_t) (l * c.codebookSize) : 0u);
        }

    // The two ends of the codebook, on the first frame.
    codes[0] = c.uniqueCodes ? 0u : (std::uint32_t) c.codebookSize - 1u;

    return codes;
}

void checkRvq(const RvqCase& c, unsigned seed, bool runCpu)
{
    auto codes = rvqCodes(c, seed);
    auto table = spreadValues(c.tableLevels * c.codebookSize * c.dimension, seed + 1u, 1.f);
    auto expected = rvqReference(codes, table, c);

    auto kernel = RvqDequantize {};
    kernel.setShape(c.levels, c.codeStride, c.codebookSize, c.dimension);

    if (runCpu)
    {
        auto output = sized(c.frames * c.dimension);
        auto executor = eacp::GPU::CpuCompute::Executor {kernel};
        auto bindings = eacp::GPU::CpuCompute::Bindings {};
        check(bindings.set(kernel.codes, spanOf(codes)));
        check(bindings.set(kernel.table, spanOf(table)));
        check(bindings.set(kernel.output, spanOf(output)));
        check(executor.dispatch(bindings, c.dimension, c.frames));
        check(exactlyEqual(output, expected), "cpu");
    }

    if (hasDevice())
    {
        auto codeBuffer = uintStorageOf(codes);
        auto tableBuffer = storageOf(table);
        auto output = outputFor(c.frames * c.dimension);
        kernel.codes = codeBuffer;
        kernel.table = tableBuffer;
        kernel.output = output;
        kernel.prepare();
        check(kernel.isValid());

        auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            kernel.dispatch(pass, c.frames);
        }

        commands.commit();
        check(exactlyEqual(readBack(output, c.frames * c.dimension), expected), "gpu");
    }
}
} // namespace

auto tRvqSmall = test("EDSL/Codec/RvqDequantize/small") = []
{
    checkRvq({3, 5, 7, 6, 37, 19, false}, 41u, true);
    checkRvq({2, 4, 4, 4, 16, 33, true}, 43u, true);
    checkRvq({1, 0, 3, 2, 8, 5, false}, 47u, true);
};

// mrt2's real table, [64][1024][256], twelve levels of it used, over a few
// frames.
auto tRvqRealTable = test("EDSL/Codec/RvqDequantize/realTable") = []
{
    checkRvq({4, 12, 64, 64, 1024, 256, false}, 53u, true);
};
