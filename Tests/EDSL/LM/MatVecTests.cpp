#include "Harness.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Weights = MatVec::Weights;
using Activation = MatVec::Activation;

struct Shape
{
    int rows = 0; // rows of W
    int columns = 0;
    int rowStart = 0;
    int rowCount = 0; // rows computed
    int inputCount = 1;
    int outputOffset = 0;
    int outputStride = 0; // 0: rowCount
};

struct Matrix
{
    Weights weights;
    Affine8Matrix affine;
    BFloat16Matrix bf16;

    float at(int row, int column) const
    {
        return weights == Weights::Affine8 ? affine.weight(row, column)
                                           : bf16.weight(row, column);
    }
};

Matrix makeMatrix(Weights weights, int rows, int columns, unsigned seed)
{
    auto values = spreadValues(rows * columns, seed, 0.5f);

    // Give every row an offset of its own, so the affine bias is not ~0 and a
    // kernel that dropped the b * sum(x) term fails.
    for (auto row = 0; row < rows; ++row)
        for (auto column = 0; column < columns; ++column)
            values[row * columns + column] += 0.05f * (float) ((row % 7) - 3);

    auto matrix = Matrix {weights, {}, {}};

    if (weights == Weights::Affine8)
        matrix.affine = quantizeAffine8(values, rows, columns);
    else
        matrix.bf16 = toBFloat16(values, rows, columns);

    return matrix;
}

int outputSize(const Shape& shape)
{
    auto stride = shape.outputStride == 0 ? shape.rowCount : shape.outputStride;
    return shape.outputOffset + (shape.inputCount - 1) * stride + shape.rowCount;
}

Vector<double> reference(const Matrix& matrix,
                         const Vector<float>& input,
                         const Vector<float>& bias,
                         const Vector<float>& initial,
                         const Shape& shape,
                         const MatVec::Options& options,
                         float cap)
{
    auto expected = Vector<double>();
    expected.resize(initial.size());

    for (auto i = 0; i < initial.size(); ++i)
        expected[i] = initial[i];

    auto stride = shape.outputStride == 0 ? shape.rowCount : shape.outputStride;

    for (auto m = 0; m < shape.inputCount; ++m)
    {
        for (auto i = 0; i < shape.rowCount; ++i)
        {
            auto row = shape.rowStart + i;
            auto total = 0.0;

            for (auto k = 0; k < shape.columns; ++k)
                total += (double) input[m * shape.columns + k] * matrix.at(row, k);

            auto round = [&](double value)
            {
                return options.roundToBFloat16 ? (double) fromBFloat16(toBFloat16((float) value))
                                               : value;
            };

            total = round(total);

            if (options.bias)
                total = round(total + bias[row]);

            if (options.roundToBFloat16)
            {
                // MLX's bf16 ops: every intermediate rounded (see
                // geluTanhBFloat16 / softcapBFloat16).
                if (options.activation == Activation::GeluTanh)
                {
                    auto x = total;
                    auto cube = round(x * x * x);
                    auto inner = round(x + round(0.044677734375 * cube));
                    auto t = round(std::tanh(round(0.796875 * inner)));
                    total = round(round(0.5 * x) * round(1.0 + t));
                }
                else if (options.activation == Activation::Softcap)
                {
                    total = round(round(std::tanh(round(total / cap))) * cap);
                }
            }
            else if (options.activation == Activation::GeluTanh)
                total = geluTanhReference(total);
            else if (options.activation == Activation::Softcap)
                total = softcapReference(total, cap);

            expected[shape.outputOffset + m * stride + i] = total;
        }
    }

    return expected;
}

constexpr auto tolerance = 2e-4;

void checkMatVec(const MatVec::Options& options,
                 const Shape& shape,
                 unsigned seed,
                 double allowed = tolerance)
{
    const auto matrix = makeMatrix(options.weights, shape.rows, shape.columns, seed);
    const auto input = spreadValues(shape.inputCount * shape.columns, seed + 1u, 1.f);
    const auto bias = spreadValues(shape.rows, seed + 2u, 2.f);
    // A sentinel everywhere the kernel must not store.
    const auto initial = filledWith(outputSize(shape), -777.f);
    const auto cap = 3.f;

    const auto expected = reference(matrix, input, bias, initial, shape, options, cap);

    auto kernel = MatVec {options};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.input, input);

            if (options.weights == Weights::Affine8)
            {
                run.in(kernel.weights, asFloatWords(matrix.affine.words));
                run.in(kernel.scales, asFloatWords(matrix.affine.scales));
                run.in(kernel.biases, asFloatWords(matrix.affine.biases));
            }
            else
            {
                run.in(kernel.weights, asFloatWords(matrix.bf16.values));
            }

            if (options.bias)
                run.in(kernel.bias, bias);

            auto output = run.out(kernel.output, initial);

            kernel.columns = (unsigned) shape.columns;
            kernel.rowStart = (unsigned) shape.rowStart;
            kernel.rowCount = (unsigned) shape.rowCount;
            kernel.inputCount = (unsigned) shape.inputCount;
            kernel.outputOffset = (unsigned) shape.outputOffset;
            kernel.outputStride = (unsigned) shape.outputStride;
            kernel.cap = cap;

            run.dispatch(kernel,
                         kernel.threadCount(shape.rowCount, shape.inputCount),
                         [&](eacp::GPU::ComputePass& pass)
                         { kernel.dispatch(pass, shape.rowCount, shape.inputCount); });

            allClose(run.floatsOf(output),
                     expected,
                     allowed,
                     std::string(run.name()) + " " + std::to_string(shape.rows) + "x"
                         + std::to_string(shape.columns));
        });
}

MatVec::Options affine(int rowsPerSimdGroup = 4, int simdGroups = 2)
{
    auto options = MatVec::Options {};
    options.rowsPerSimdGroup = rowsPerSimdGroup;
    options.simdGroups = simdGroups;
    return options;
}
} // namespace

// Rows that leave the last group ragged at every tiling, and inputs a few
// groups long, so some lanes of a SIMD group walk one record and some none.
auto tMatVecAffineRaggedRows = test("EDSL/LM/MatVec/affineRaggedRows") = []
{
    for (const auto rowsPerSimd: {1, 2, 4, 8})
        for (const auto simdGroups: {1, 2, 4})
            checkMatVec(affine(rowsPerSimd, simdGroups), {37, 192, 0, 37}, 101u);
};

// One input row wider than a SIMD group's step (512), so lanes take several
// records, and a K that is not a multiple of the step.
auto tMatVecAffineWide = test("EDSL/LM/MatVec/affineWide") = []
{
    checkMatVec(affine(), {75, 1024, 0, 75}, 202u);
    checkMatVec(affine(), {29, 1600, 0, 29}, 203u);
};

auto tMatVecBiasGelu = test("EDSL/LM/MatVec/biasAndGelu") = []
{
    auto options = affine();
    options.bias = true;
    options.activation = Activation::GeluTanh;
    checkMatVec(options, {77, 320, 0, 77}, 303u);
};

// The sliced logits: rows [13, 63) of a 101-row W, bias by weight row, cap.
auto tMatVecSliceSoftcap = test("EDSL/LM/MatVec/rowSliceAndSoftcap") = []
{
    auto options = affine();
    options.bias = true;
    options.activation = Activation::Softcap;
    checkMatVec(options, {101, 128, 13, 50}, 404u);
};

// Several input rows into a strided, offset output.
auto tMatVecBatched = test("EDSL/LM/MatVec/batchedInputs") = []
{
    auto options = affine(2, 2);
    options.bias = true;
    checkMatVec(options, {19, 256, 0, 19, 3, 5, 24}, 505u);
};

auto tMatVecBFloat16 = test("EDSL/LM/MatVec/bfloat16") = []
{
    auto options = affine();
    options.weights = Weights::BFloat16;
    checkMatVec(options, {45, 136, 0, 45}, 606u);

    options.bias = true;
    options.activation = Activation::GeluTanh;
    checkMatVec(options, {33, 1000, 0, 33}, 607u);
    checkMatVec(options, {40, 256, 7, 20, 2, 1, 0}, 608u);
};

// MLX's bf16 compute dtype at the store: the logits path (product and bias
// rounded, then the cap's ops each rounded) and the FFN's (gelu's ops each
// rounded). An f32 sum that lands within an ulp of a bf16 rounding boundary
// may round the other way than the double reference, so one bf16 ulp is
// allowed.
auto tMatVecRounding = test("EDSL/LM/MatVec/bfloat16Rounding") = []
{
    constexpr auto oneBFloat16Ulp = 1.0 / 128.0;

    auto options = affine();
    options.bias = true;
    options.roundToBFloat16 = true;
    options.activation = Activation::Softcap;
    checkMatVec(options, {300, 768, 70, 200}, 701u, oneBFloat16Ulp);

    options.activation = Activation::GeluTanh;
    checkMatVec(options, {96, 1024, 0, 96}, 702u, oneBFloat16Ulp);
};

// MLX qmv_fast's walk (8 weights per lane, 256 per step): the same sums, so
// the same results up to f32 order against the double reference; ragged rows,
// a K that is not a multiple of 256, a slice with bias and the rounded paths.
auto tMatVecMlxOrder = test("EDSL/LM/MatVec/mlxOrder") = []
{
    constexpr auto oneBFloat16Ulp = 1.0 / 128.0;

    for (const auto rowsPerSimd: {1, 2, 4})
    {
        auto options = affine(rowsPerSimd, 2);
        options.mlxOrder = true;
        checkMatVec(options, {37, 768, 0, 37}, 801u);
        checkMatVec(options, {29, 1600, 0, 29}, 802u);
    }

    auto options = affine(4, 2);
    options.mlxOrder = true;
    options.bias = true;
    options.roundToBFloat16 = true;
    options.activation = Activation::Softcap;
    checkMatVec(options, {300, 768, 70, 200}, 803u, oneBFloat16Ulp);
    options.activation = Activation::GeluTanh;
    checkMatVec(options, {96, 1024, 0, 96}, 804u, oneBFloat16Ulp);
};
