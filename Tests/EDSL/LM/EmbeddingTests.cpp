#include "Harness.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Weights = EmbeddingSum::Weights;

struct Case
{
    Weights weights = Weights::Affine8;
    int vocab = 0;
    int dimension = 0;
    Vector<std::uint32_t> ids;
    int idBase = 0;
    int idStride = 0;
    float factor = 1.f;
    bool accumulate = false;
    bool rounding = true;
};

void checkEmbedding(const Case& c, unsigned seed)
{
    const auto values = spreadValues(c.vocab * c.dimension, seed, 1.f);
    const auto affine = c.weights == Weights::Affine8
                            ? quantizeAffine8(values, c.vocab, c.dimension)
                            : Affine8Matrix {};
    const auto bf16 = c.weights == Weights::BFloat16
                          ? toBFloat16(values, c.vocab, c.dimension)
                          : BFloat16Matrix {};
    const auto initial = spreadValues(c.dimension, seed + 1u, 1.f);

    auto expected = Vector<double>();

    for (auto d = 0; d < c.dimension; ++d)
    {
        auto sum = 0.0;

        for (auto n = 0; n < c.ids.size(); ++n)
        {
            auto id = c.idBase + (int) c.ids[n] + n * c.idStride;

            if (c.weights == Weights::BFloat16)
                sum += bf16.weight(id, d);
            else
                sum += c.rounding ? affine.weightAsBFloat16(id, d) : affine.weight(id, d);
        }

        expected.push_back((c.accumulate ? initial[d] : 0.0) + sum * c.factor);
    }

    auto kernel = EmbeddingSum {c.weights, c.rounding};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.ids, c.ids);

            if (c.weights == Weights::Affine8)
            {
                run.in(kernel.table, asFloatWords(affine.words));
                run.in(kernel.scales, asFloatWords(affine.scales));
                run.in(kernel.biases, asFloatWords(affine.biases));
            }
            else
            {
                run.in(kernel.table, asFloatWords(bf16.values));
            }

            // Not accumulating, the output starts as NaN: what it held must
            // not leak into the result.
            auto output = run.out(kernel.output,
                                  c.accumulate ? initial
                                               : filledWith(c.dimension, std::nanf("")));

            kernel.dimension = (unsigned) c.dimension;
            kernel.tokenCount = (unsigned) c.ids.size();
            kernel.idBase = (unsigned) c.idBase;
            kernel.idStride = (unsigned) c.idStride;
            kernel.accumulate = c.accumulate ? 1u : 0u;
            kernel.factor = c.factor;

            run.dispatch(kernel, c.dimension / 4);

            allClose(run.floatsOf(output), expected, 1e-5, run.name());
        });
}
} // namespace

// The temporal transformer's input: the mean of 12 levels' embeddings times
// sqrt(1024), from codes: unique id = 6 + level * 1024 + code, so idBase 6
// and idStride 1024 over the real 12294-row vocabulary.
auto tEmbeddingLevelsMean = test("EDSL/LM/Embedding/levelsMeanScaled") = []
{
    auto c = Case {};
    c.vocab = 6 + 12 * 1024;
    c.dimension = 64;
    c.ids = {3, 1023, 0, 4, 4, 700, 1, 2, 8, 512, 6, 1023};
    c.idBase = 6;
    c.idStride = 1024;
    c.factor = 32.f / 12.f;
    checkEmbedding(c, 121u);
};

// The depth transformer's input at level L > 0: one unique id, times 32.
// Also the unrounded dequantisation, for comparison.
auto tEmbeddingDepthInput = test("EDSL/LM/Embedding/depthInputAndRounding") = []
{
    auto c = Case {};
    c.vocab = 150;
    c.dimension = 256;
    c.ids = {137};
    c.factor = 32.f;
    checkEmbedding(c, 125u);

    c.rounding = false;
    checkEmbedding(c, 126u);
};

auto tEmbeddingAccumulate = test("EDSL/LM/Embedding/accumulateAndOddCounts") = []
{
    auto c = Case {};
    c.vocab = 37;
    c.dimension = 128;
    c.ids = {36, 0, 17, 17, 5};
    c.factor = 0.2f;
    c.accumulate = true;
    checkEmbedding(c, 131u);

    c.ids = {11};
    c.accumulate = false;
    c.factor = 1.f;
    checkEmbedding(c, 132u);
};

auto tEmbeddingBFloat16 = test("EDSL/LM/Embedding/bfloat16") = []
{
    auto c = Case {};
    c.weights = Weights::BFloat16;
    c.vocab = 23;
    c.dimension = 68;
    c.ids = {22, 1, 13};
    c.factor = 1.f / 3.f;
    checkEmbedding(c, 141u);
};

// The MuLan path's bf16 sum in MLX's order (8 partials, row n into n % 8,
// partials added 0..7, every add rounded), read past an idsOffset, and the
// f32 mean with its bf16 rounding (the regular branch): both bit-exact
// against the host doing the same float operations — every step is an f32
// add or multiply of bf16 values and a round, deterministic everywhere.
auto tEmbeddingMlxSums = test("EDSL/LM/Embedding/mlxSumsAndIdsOffset") = []
{
    constexpr auto vocab = 40;
    constexpr auto dimension = 128;
    const auto values = spreadValues(vocab * dimension, 151u, 3.f);
    const auto affine = quantizeAffine8(values, vocab, dimension);
    const auto table = toBFloat16(values, vocab, dimension);
    const auto round = [](float v) { return fromBFloat16(toBFloat16(v)); };

    auto ids = Vector<std::uint32_t> {99, 98, 3, 17, 39, 0, 5, 5, 21, 30, 11, 2, 8, 33};
    constexpr auto offset = 2;

    for (const auto count: {12, 7})
    {
        auto expected = Vector<double>();

        for (auto d = 0; d < dimension; ++d)
        {
            float partials[8] = {};

            for (auto n = 0; n < count; ++n)
            {
                auto w = affine.weightAsBFloat16((int) ids[offset + n], d);
                partials[n % 8] = n < 8 ? w : round(partials[n % 8] + w);
            }

            auto sum = partials[0];

            for (auto p = 1; p < 8; ++p)
                sum = round(sum + partials[p]);

            expected.push_back(sum);
        }

        auto kernel = EmbeddingSum {{.weights = Weights::Affine8,
                                     .summation = EmbeddingSum::Summation::BFloat16Strided8}};

        forEachBackend(
            [&](bool onDevice)
            {
                auto run = KernelRun {onDevice};
                run.in(kernel.ids, ids);
                run.in(kernel.table, asFloatWords(affine.words));
                run.in(kernel.scales, asFloatWords(affine.scales));
                run.in(kernel.biases, asFloatWords(affine.biases));
                auto output = run.out(kernel.output, filledWith(dimension, std::nanf("")));

                kernel.dimension = (unsigned) dimension;
                kernel.tokenCount = (unsigned) count;
                kernel.idsOffset = (unsigned) offset;
                kernel.factor = 1.f;
                run.dispatch(kernel, dimension / 4);

                allClose(run.floatsOf(output), expected, 0.0, std::string(run.name()) + " bf16 sum");
            });
    }

    // The regular branch: f32 sum of bf16 rows, * (1 / count), rounded.
    constexpr auto count = 9;
    auto expected = Vector<double>();

    for (auto d = 0; d < dimension; ++d)
    {
        auto sum = 0.f;

        for (auto n = 0; n < count; ++n)
            sum += table.weight((int) ids[offset + n], d);

        expected.push_back(round(sum * (1.f / (float) count)));
    }

    auto kernel = EmbeddingSum {{.weights = Weights::BFloat16, .roundOutput = true}};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.ids, ids);
            run.in(kernel.table, asFloatWords(table.values));
            auto output = run.out(kernel.output, filledWith(dimension, std::nanf("")));

            kernel.dimension = (unsigned) dimension;
            kernel.tokenCount = (unsigned) count;
            kernel.idsOffset = (unsigned) offset;
            kernel.factor = 1.f / (float) count;
            run.dispatch(kernel, dimension / 4);

            allClose(run.floatsOf(output), expected, 0.0, std::string(run.name()) + " mean");
        });
};
