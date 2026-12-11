#include "CodecTestSupport.h"

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
// What a convolution test runs over: the host tensors and the size of the
// output buffer, which is larger than the output when the output is written
// into a wider tensor through strides. Elements the kernel does not write keep
// the sentinel, on both sides.
struct ConvData
{
    Vector<float> input;
    Vector<float> weight;
    Vector<float> bias;
    Vector<float> residual;
    int outputCount = 0;
};

constexpr auto sentinel = -12345.f;

ActivationStrides denseStrides(ActivationStrides strides, int time, int freq, int channels)
{
    if (strides.pixel == 0)
        strides.pixel = channels;

    if (strides.batch == 0)
        strides.batch = time * freq * strides.pixel;

    return strides;
}

// The scalar references, in double. Forward is mx.conv2d's cross-correlation
// over the zero-padded input; transposed is the textbook scatter
// y[i*s + k*d] += w[k] x[i] into the full output, then the crop.
template <typename Shape>
double residualAt(const Shape& shape,
                  const ConvData& data,
                  int outputTime,
                  int outputFreq,
                  int b,
                  int t,
                  int f,
                  int n)
{
    if (data.residual.size() == 0)
        return 0.0;

    auto rt = shape.residualTimeRate;
    auto rf = shape.residualFreqRate;
    auto strides =
        denseStrides(shape.residual, outputTime / rt, outputFreq / rf, shape.outputChannels);

    return data.residual[b * strides.batch
                         + ((t / rt) * (outputFreq / rf) + f / rf) * strides.pixel + n];
}

double activate(float x, bool elu)
{
    return elu ? eluReference(x) : (double) x;
}

Vector<double> referenceConv(const Conv2dShape& shape, const ConvData& data, bool elu)
{
    auto expected = zeroesDouble(data.outputCount);

    for (auto i = 0; i < data.outputCount; ++i)
        expected[i] = sentinel;

    auto outT = shape.outputTime();
    auto outF = shape.outputFreq();
    auto in = denseStrides(shape.input, shape.inputTime, shape.inputFreq, shape.inputChannels);
    auto out = denseStrides(shape.output, outT, outF, shape.outputChannels);

    for (auto b = 0; b < shape.batch; ++b)
        for (auto t = 0; t < outT; ++t)
            for (auto f = 0; f < outF; ++f)
                for (auto n = 0; n < shape.outputChannels; ++n)
                {
                    auto sum = (double) data.bias[n];

                    for (auto a = 0; a < shape.kernelTime; ++a)
                        for (auto c = 0; c < shape.kernelFreq; ++c)
                        {
                            auto ti = t * shape.strideTime + a * shape.dilationTime;
                            auto fi = f * shape.strideFreq + c * shape.dilationFreq
                                      - shape.freqPadLeft;

                            if (ti >= shape.inputTime || fi < 0 || fi >= shape.inputFreq)
                                continue;

                            for (auto ci = 0; ci < shape.inputChannels; ++ci)
                            {
                                auto x = data.input[b * in.batch
                                                    + (ti * shape.inputFreq + fi) * in.pixel
                                                    + ci];
                                auto w = data.weight[((n * shape.kernelTime + a)
                                                          * shape.kernelFreq
                                                      + c)
                                                         * shape.inputChannels
                                                     + ci];
                                sum += (double) w * activate(x, elu);
                            }
                        }

                    sum += residualAt(shape, data, outT, outF, b, t, f, n);
                    expected[b * out.batch + (t * outF + f) * out.pixel + n] = sum;
                }

    return expected;
}

Vector<double> referenceConvTranspose(const ConvTranspose2dShape& shape,
                                      const ConvData& data,
                                      bool elu)
{
    auto expected = zeroesDouble(data.outputCount);

    for (auto i = 0; i < data.outputCount; ++i)
        expected[i] = sentinel;

    auto fullT = (shape.inputTime - 1) * shape.strideTime
                 + effectiveKernel(shape.kernelTime, shape.dilationTime);
    auto fullF = (shape.inputFreq - 1) * shape.strideFreq
                 + effectiveKernel(shape.kernelFreq, shape.dilationFreq);
    auto in = denseStrides(shape.input, shape.inputTime, shape.inputFreq, shape.inputChannels);
    auto out = denseStrides(shape.output, shape.outputTime, shape.outputFreq, shape.outputChannels);
    auto full = zeroesDouble(fullT * fullF * shape.outputChannels);

    for (auto b = 0; b < shape.batch; ++b)
    {
        for (auto i = 0; i < full.size(); ++i)
            full[i] = 0.0;

        for (auto i = 0; i < shape.inputTime; ++i)
            for (auto j = 0; j < shape.inputFreq; ++j)
                for (auto a = 0; a < shape.kernelTime; ++a)
                    for (auto c = 0; c < shape.kernelFreq; ++c)
                    {
                        auto y = i * shape.strideTime + a * shape.dilationTime;
                        auto x = j * shape.strideFreq + c * shape.dilationFreq;

                        for (auto n = 0; n < shape.outputChannels; ++n)
                        {
                            auto sum = 0.0;

                            for (auto ci = 0; ci < shape.inputChannels; ++ci)
                            {
                                auto value =
                                    data.input[b * in.batch
                                               + (i * shape.inputFreq + j) * in.pixel + ci];
                                auto w = data.weight[((n * shape.kernelTime + a)
                                                          * shape.kernelFreq
                                                      + c)
                                                         * shape.inputChannels
                                                     + ci];
                                sum += (double) w * activate(value, elu);
                            }

                            full[(y * fullF + x) * shape.outputChannels + n] += sum;
                        }
                    }

        for (auto t = 0; t < shape.outputTime; ++t)
            for (auto f = 0; f < shape.outputFreq; ++f)
                for (auto n = 0; n < shape.outputChannels; ++n)
                {
                    auto y = t + shape.timeOffset;
                    auto x = f + shape.freqOffset;
                    auto value = y < fullT && x < fullF
                                     ? full[(y * fullF + x) * shape.outputChannels + n]
                                     : 0.0;

                    value += data.bias[n];
                    value += residualAt(
                        shape, data, shape.outputTime, shape.outputFreq, b, t, f, n);

                    expected[b * out.batch + (t * shape.outputFreq + f) * out.pixel + n] =
                        value;
                }
    }

    return expected;
}

template <typename Shape>
Vector<float> runOnCpu(Conv2d& kernel, const Shape& shape, const ConvData& data)
{
    auto output = filledWith(data.outputCount, sentinel);
    kernel.setShape(shape);

    auto executor = eacp::GPU::CpuCompute::Executor {kernel};
    check(executor.isValid(), "cpu: " + executor.reason());

    if (!executor.isValid())
        return output;

    auto bindings = eacp::GPU::CpuCompute::Bindings {};
    check(bindings.set(kernel.input, spanOf(data.input)));
    check(bindings.set(kernel.weight, spanOf(data.weight)));
    check(bindings.set(kernel.bias, spanOf(data.bias)));

    if (kernel.options.addResidual)
        check(bindings.set(kernel.residual, spanOf(data.residual)));

    check(bindings.set(kernel.output, spanOf(output)));

    auto grid = kernel.grid();
    check(executor.dispatch(bindings, grid.width, grid.height), "cpu: the dispatch ran");
    return output;
}

template <typename Shape>
Vector<float> runOnGpu(Conv2d& kernel, const Shape& shape, const ConvData& data)
{
    auto initial = filledWith(data.outputCount, sentinel);
    auto inputBuffer = storageOf(data.input);
    auto weightBuffer = storageOf(data.weight);
    auto biasBuffer = storageOf(data.bias);
    auto residualBuffer =
        storageOf(data.residual.size() > 0 ? data.residual : filledWith(1, 0.f));
    auto output = storageOf(initial);

    kernel.input = inputBuffer;
    kernel.weight = weightBuffer;
    kernel.bias = biasBuffer;
    kernel.residual = residualBuffer;
    kernel.output = output;
    kernel.prepare();
    check(kernel.isValid(), "gpu: the pipeline built");

    auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        kernel.dispatch(pass, shape);
    }

    commands.commit();
    return readBack(output, data.outputCount);
}

constexpr auto tolerance = 1e-4;

template <typename Shape>
ConvData makeData(const Shape& shape, int outputTime, int outputFreq, bool residual, unsigned seed)
{
    auto data = ConvData {};
    auto in = denseStrides(shape.input, shape.inputTime, shape.inputFreq, shape.inputChannels);
    auto out = denseStrides(shape.output, outputTime, outputFreq, shape.outputChannels);
    auto inner = shape.kernelTime * shape.kernelFreq * shape.inputChannels;

    // The extent the strides reach, which is the whole wider tensor when a
    // group's block is read out of one.
    auto inputCount = (shape.batch - 1) * in.batch
                      + (shape.inputTime * shape.inputFreq - 1) * in.pixel
                      + shape.inputChannels;
    auto outputCount = (shape.batch - 1) * out.batch
                       + (outputTime * outputFreq - 1) * out.pixel + shape.outputChannels;

    data.input = spreadValues(inputCount, seed, 2.f);
    data.weight = spreadValues(shape.outputChannels * inner,
                               seed + 1u,
                               1.f / std::sqrt((float) inner));
    data.bias = spreadValues(shape.outputChannels, seed + 2u, 0.5f);
    data.outputCount = outputCount;

    if (residual)
    {
        auto res = denseStrides(shape.residual,
                                outputTime / shape.residualTimeRate,
                                outputFreq / shape.residualFreqRate,
                                shape.outputChannels);
        auto count = (shape.batch - 1) * res.batch
                     + ((outputTime / shape.residualTimeRate)
                            * (outputFreq / shape.residualFreqRate)
                        - 1)
                           * res.pixel
                     + shape.outputChannels;
        data.residual = spreadValues(count, seed + 3u, 1.f);
    }

    return data;
}

void checkConv(const Conv2dShape& shape,
               Conv2dOptions options,
               unsigned seed,
               bool runCpu = true)
{
    options.kind = ConvKind::Forward;
    auto data =
        makeData(shape, shape.outputTime(), shape.outputFreq(), options.addResidual, seed);
    auto expected = referenceConv(shape, data, options.applyEluToInput);
    auto kernel = Conv2d {options};

    if (runCpu)
        check(allClose(runOnCpu(kernel, shape, data), expected, tolerance, "cpu"));

    if (hasDevice())
        check(allClose(runOnGpu(kernel, shape, data), expected, tolerance, "gpu"));
}

void checkConvTranspose(const ConvTranspose2dShape& shape,
                        Conv2dOptions options,
                        unsigned seed,
                        bool runCpu = true)
{
    options.kind = ConvKind::Transposed;
    auto data =
        makeData(shape, shape.outputTime, shape.outputFreq, options.addResidual, seed);
    auto expected = referenceConvTranspose(shape, data, options.applyEluToInput);
    auto kernel = Conv2d {options};

    if (runCpu)
        check(allClose(runOnCpu(kernel, shape, data), expected, tolerance, "cpu"));

    if (hasDevice())
        check(allClose(runOnGpu(kernel, shape, data), expected, tolerance, "gpu"));
}

// A split-K dispatch and its reduce, recorded into one pass as the decoder
// records them.
template <typename Shape>
Vector<float> runSplitOnGpu(Conv2dOptions options, const Shape& shape, const ConvData& data, int splits)
{
    auto residual = options.addResidual;
    options.splitK = true;
    options.addResidual = false;

    auto kernel = Conv2d {options};
    auto reduce = Conv2dSplitReduce {residual};
    kernel.setShape(shape, splits);

    auto inputBuffer = storageOf(data.input);
    auto weightBuffer = storageOf(data.weight);
    auto biasBuffer = storageOf(data.bias);
    auto residualBuffer =
        storageOf(data.residual.size() > 0 ? data.residual : filledWith(1, 0.f));
    auto partials = storageOf(filledWith((int) kernel.partialCount(), sentinel));
    auto output = storageOf(filledWith(data.outputCount, sentinel));

    kernel.input = inputBuffer;
    kernel.weight = weightBuffer;
    kernel.output = partials;
    reduce.partials = partials;
    reduce.bias = biasBuffer;
    reduce.residual = residualBuffer;
    reduce.output = output;
    kernel.prepare();
    reduce.prepare();
    check(kernel.isValid() && reduce.isValid(), "gpu: the pipelines built");

    auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

    {
        auto pass = commands.beginCompute();
        kernel.dispatch(pass, shape, splits);
        reduce.setFrom(kernel);
        reduce.dispatch(pass);
    }

    commands.commit();
    return readBack(output, data.outputCount);
}

void checkSplitConv(const Conv2dShape& shape, Conv2dOptions options, unsigned seed, int splits)
{
    if (!hasDevice())
        return;

    auto data =
        makeData(shape, shape.outputTime(), shape.outputFreq(), options.addResidual, seed);
    auto expected = referenceConv(shape, data, options.applyEluToInput);
    check(allClose(runSplitOnGpu(options, shape, data, splits), expected, tolerance, "split"));
}

void checkSplitConvTranspose(const ConvTranspose2dShape& shape,
                             Conv2dOptions options,
                             unsigned seed,
                             int splits)
{
    if (!hasDevice())
        return;

    options.kind = ConvKind::Transposed;
    auto data =
        makeData(shape, shape.outputTime, shape.outputFreq, options.addResidual, seed);
    auto expected = referenceConvTranspose(shape, data, options.applyEluToInput);
    check(allClose(runSplitOnGpu(options, shape, data, splits), expected, tolerance, "split"));
}

Conv2dShape oddShape()
{
    auto shape = Conv2dShape {};
    shape.batch = 2;
    shape.inputTime = 6;
    shape.inputFreq = 11;
    shape.inputChannels = 7;
    shape.outputChannels = 13;
    shape.kernelTime = 3;
    shape.kernelFreq = 3;
    shape.freqPadLeft = 1;
    shape.freqPadRight = 1;
    return shape;
}
} // namespace

// Odd everything: seven input channels so a 32-deep slab spans taps mid-way, 13
// output channels, a ragged row tile, two batches.
auto tConvOddSizes = test("EDSL/Codec/Conv2d/oddSizes") = []
{
    checkConv(oddShape(), {}, 101u);
    checkConv(oddShape(), {.applyEluToInput = true}, 102u);
};

// Stride and dilation on both axes, asymmetric padding, and more than one
// column tile of output channels.
auto tConvStrideDilation = test("EDSL/Codec/Conv2d/strideDilation") = []
{
    auto shape = Conv2dShape {};
    shape.inputTime = 9;
    shape.inputFreq = 17;
    shape.inputChannels = 5;
    shape.outputChannels = 70;
    shape.kernelTime = 2;
    shape.kernelFreq = 5;
    shape.strideTime = 2;
    shape.strideFreq = 3;
    shape.dilationTime = 2;
    shape.dilationFreq = 1;
    shape.freqPadLeft = 2;
    shape.freqPadRight = 1;

    checkConv(shape, {}, 201u);

    shape.dilationTime = 1;
    shape.dilationFreq = 2;
    shape.freqPadLeft = 0;
    shape.freqPadRight = 3;
    checkConv(shape, {.applyEluToInput = true}, 202u);
};

// The decoder's second conv of a residual unit: ELU in, 3x3 with history and
// SpectroStream's padding, and the shortcut added through a nearest upsample.
auto tConvResidual = test("EDSL/Codec/Conv2d/eluResidualUpsample") = []
{
    auto shape = Conv2dShape::spectroStream(2, 4, 20, 33, 19, 3, 3);
    check(shape.inputTime == 6 && shape.freqPadLeft == 1 && shape.freqPadRight == 1);
    check(shape.outputTime() == 4 && shape.outputFreq() == 20);

    shape.residualTimeRate = 1;
    shape.residualFreqRate = 2;
    checkConv(shape, {.applyEluToInput = true, .addResidual = true}, 301u);

    shape.residualTimeRate = 2;
    shape.residualFreqRate = 1;
    checkConv(shape, {.addResidual = true}, 302u);

    // The identity shortcut, which is the unit's own input read at the output's
    // resolution.
    shape.residualTimeRate = 1;
    shape.residualFreqRate = 1;
    checkConv(shape, {.applyEluToInput = true, .addResidual = true}, 303u);
};

// BatchedParallelChannels without copies: two groups read as channel blocks of
// one [T][F][2 * Cin] tensor, written as channel blocks of one [T][F][2 * Cout]
// tensor — the 7x7 output conv's own shape, small.
auto tConvGroupLayouts = test("EDSL/Codec/Conv2d/groupLayouts") = []
{
    constexpr auto cin = 9;
    constexpr auto cout = 3;

    auto shape = Conv2dShape::spectroStream(2, 3, 24, cin, cout, 7, 7);
    check(shape.freqPadLeft == 3 && shape.freqPadRight == 3 && shape.inputTime == 9);

    shape.input = {.batch = cin, .pixel = 2 * cin};
    shape.output = {.batch = cout, .pixel = 2 * cout};
    checkConv(shape, {.applyEluToInput = true}, 401u);
};

// A dense layer as a 1x1 conv: the decoder's 256 -> 2560 input projections,
// whose inner dimension is eight slabs and whose output is forty column tiles.
auto tConvPointwise = test("EDSL/Codec/Conv2d/pointwiseDense") = []
{
    checkConv(Conv2dShape::pointwise(1, 1, 1, 256, 2560), {}, 501u);
    checkConv(Conv2dShape::pointwise(1, 2, 1, 256, 2560), {.applyEluToInput = true}, 502u);
};

// More rows than one tile: 4 x 37 positions.
auto tConvManyRows = test("EDSL/Codec/Conv2d/manyRows") = []
{
    checkConv(Conv2dShape::spectroStream(1, 4, 37, 40, 24, 3, 3),
              {.applyEluToInput = true},
              601u);
};

// The decoder's real sizes, on both backends.
auto tConvRealSizes = test("EDSL/Codec/Conv2d/realSizes") = []
{
    // input_layers_residual_unit's second conv: [1 + 2, 5, 512] -> 512.
    auto first = Conv2dShape::spectroStream(1, 1, 5, 512, 512, 3, 3);
    checkConv(first, {.applyEluToInput = true, .addResidual = true}, 701u);

    // decoder_6's second conv: [4 + 2, 480, 64] -> 64, both groups.
    auto last = Conv2dShape::spectroStream(2, 4, 480, 64, 64, 3, 3);
    checkConv(last, {.applyEluToInput = true, .addResidual = true}, 702u);

    // The output conv: 7x7, 64 -> 2 over [4 + 6, 480].
    auto output = Conv2dShape::spectroStream(2, 4, 480, 64, 2, 7, 7);
    checkConv(output, {.applyEluToInput = true}, 703u);
};

// decoder_1's and decoder_6's up-sampling convs at their real sizes.
auto tConvTransposeRealSizes = test("EDSL/Codec/ConvTranspose2d/realSizes") = []
{
    checkConvTranspose(ConvTranspose2dShape::spectroStream(2, 2, 5, 512, 256, 4, 4, 2, 2),
                       {.applyEluToInput = true},
                       951u);
    checkConvTranspose(ConvTranspose2dShape::spectroStream(2, 4, 240, 128, 64, 3, 4, 1, 2),
                       {.applyEluToInput = true},
                       952u);
};

// The four up-sampling shapes of the decoder, as SpectroStream builds them:
// causal in time with the input's history, 'same' in frequency.
auto tConvTransposeDecoderShapes = test("EDSL/Codec/ConvTranspose2d/decoderShapes") = []
{
    struct Resample
    {
        int kernelTime, kernelFreq, strideTime, strideFreq;
    };

    const Resample shapes[] = {{4, 3, 2, 1}, {4, 4, 2, 2}, {3, 4, 1, 2}, {3, 6, 1, 3}};
    auto seed = 800u;

    for (const auto& r: shapes)
    {
        auto shape = ConvTranspose2dShape::spectroStream(
            2, 3, 7, 11, 9, r.kernelTime, r.kernelFreq, r.strideTime, r.strideFreq);

        check(shape.outputTime == 3 * r.strideTime);
        check(shape.outputFreq == 7 * r.strideFreq);
        checkConvTranspose(shape, {.applyEluToInput = true}, seed++);
        checkConvTranspose(shape, {}, seed++);
    }
};

// The textbook definition at offsets and lengths of no particular mode: a
// dilated kernel, a crop on both axes, an output running past the full
// transposed extent (zero there, plus the bias), a residual through a
// two-by-three upsample, and more than one column tile.
auto tConvTransposeGeneric = test("EDSL/Codec/ConvTranspose2d/generic") = []
{
    auto shape = ConvTranspose2dShape {};
    shape.batch = 2;
    shape.inputTime = 4;
    shape.inputFreq = 5;
    shape.inputChannels = 6;
    shape.outputChannels = 67;
    shape.kernelTime = 3;
    shape.kernelFreq = 5;
    shape.strideTime = 2;
    shape.strideFreq = 3;
    shape.dilationTime = 2;
    shape.dilationFreq = 1;
    shape.timeOffset = 1;
    shape.freqOffset = 2;
    shape.outputTime = 10;
    shape.outputFreq = 18;
    shape.residualTimeRate = 2;
    shape.residualFreqRate = 3;

    checkConvTranspose(shape, {.addResidual = true}, 901u);

    shape.timeOffset = 0;
    shape.freqOffset = 0;
    shape.dilationTime = 1;
    shape.dilationFreq = 2;
    shape.outputTime = 12;
    shape.outputFreq = 21;
    checkConvTranspose(shape, {.applyEluToInput = true, .addResidual = true}, 902u);
};

// Streaming: a sequence transposed in one call (with zero history in front)
// equals the same sequence transposed a chunk at a time, each chunk carrying
// the last frames of the one before as its history. What the history stands
// in for is the overlap-add state sequence_layers' step keeps.
auto tConvTransposeStreaming = test("EDSL/Codec/ConvTranspose2d/streamingMatchesWhole") = []
{
    constexpr auto frames = 6;
    constexpr auto chunk = 2;
    constexpr auto freq = 5;
    constexpr auto cin = 10;
    constexpr auto cout = 7;

    for (const auto [kt, kf, st, sf]: {std::array {4, 4, 2, 2}, std::array {3, 4, 1, 2}})
    {
        auto history = causalTransposeHistory(kt, st, 1);
        auto whole = ConvTranspose2dShape::spectroStream(1, frames, freq, cin, cout, kt, kf, st, sf);
        auto signal = spreadValues(frames * freq * cin, 1000u + (unsigned) kt, 2.f);

        auto data = makeData(whole, whole.outputTime, whole.outputFreq, false, 1100u);
        data.input = filledWith((history + frames) * freq * cin, 0.f);

        for (auto i = 0; i < signal.size(); ++i)
            data.input[history * freq * cin + i] = signal[i];

        auto kernel = Conv2d {{.kind = ConvKind::Transposed, .applyEluToInput = true}};
        auto expected = runOnCpu(kernel, whole, data);
        auto streamed = Vector<float>();

        for (auto start = 0; start < frames; start += chunk)
        {
            auto part = ConvTranspose2dShape::spectroStream(1, chunk, freq, cin, cout, kt, kf, st, sf);
            auto partData = data;
            auto first = start;    // in the zero-prefixed sequence: history frames before `start`
            partData.input = sized((history + chunk) * freq * cin);

            for (auto i = 0; i < partData.input.size(); ++i)
                partData.input[i] = data.input[first * freq * cin + i];

            partData.outputCount = part.outputTime * part.outputFreq * cout;
            auto result = hasDevice() ? runOnGpu(kernel, part, partData)
                                      : runOnCpu(kernel, part, partData);

            for (auto i = 0; i < result.size(); ++i)
                streamed.push_back(result[i]);
        }

        auto expectedDouble = zeroesDouble(expected.size());

        for (auto i = 0; i < expected.size(); ++i)
            expectedDouble[i] = expected[i];

        check(allClose(streamed, expectedDouble, tolerance, "streamed"));
    }
};

// Split-K: the partials and their reduce give the unsplit answer, for split
// counts that divide the slabs evenly and that do not (the last split short,
// and an inner dimension that is not a whole number of slabs), with the
// residual and its upsampling applied by the reduce, and strided outputs.
auto tConvSplitK = test("EDSL/Codec/Conv2d/splitK") = []
{
    // input_unit's conv: 144 slabs.
    auto unit = Conv2dShape::spectroStream(1, 1, 5, 512, 512, 3, 3);
    unit.residual = {.batch = 5 * 512 * 3, .pixel = 512};
    checkSplitConv(unit, {.applyEluToInput = true, .addResidual = true}, 901u, 16);
    checkSplitConv(unit, {.applyEluToInput = true}, 902u, 7);

    // An inner dimension of 9 * 37 = 333, not whole slabs; odd rows; two batches.
    auto odd = Conv2dShape::spectroStream(2, 3, 11, 37, 70, 3, 3);
    odd.output = {.batch = 3 * 11 * 80, .pixel = 80};
    checkSplitConv(odd, {}, 903u, 3);

    // The pointwise input layer.
    checkSplitConv(Conv2dShape::pointwise(1, 1, 1, 2560, 2560), {.applyEluToInput = true, .addResidual = true}, 904u, 8);

    // decoder_1's conv over decoder_1's shortcut, residual upsampled (2, 2).
    auto level1 = Conv2dShape::spectroStream(2, 4, 10, 256, 256, 3, 3);
    level1.residualTimeRate = 2;
    level1.residualFreqRate = 2;
    checkSplitConv(level1, {.applyEluToInput = true, .addResidual = true}, 905u, 8);

    // decoder_0's and decoder_1's transposed convs, decoder_1's input read as
    // two groups out of one 1024-channel tensor.
    checkSplitConvTranspose(ConvTranspose2dShape::spectroStream(1, 1, 5, 512, 1024, 4, 3, 2, 1),
                            {.applyEluToInput = true},
                            906u,
                            16);

    auto grouped = ConvTranspose2dShape::spectroStream(2, 2, 5, 512, 256, 4, 4, 2, 2);
    grouped.input = {.batch = 512, .pixel = 1024};
    checkSplitConvTranspose(grouped, {.applyEluToInput = true}, 907u, 32);

    check(Conv2d::suggestedSplits(unit) > 1, "a 5-row layer splits");
    check(Conv2d::suggestedSplits(Conv2dShape::spectroStream(2, 4, 480, 256, 256, 3, 3)) == 1,
          "a layer of 240 threadgroups does not");
};
