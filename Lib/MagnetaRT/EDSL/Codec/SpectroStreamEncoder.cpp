#include "SpectroStreamEncoder.h"

#include "AvgPool2d.h"
#include "Conv2d.h"
#include "CopyBlocks.h"
#include "InverseStft.h"
#include "RvqQuantize.h"
#include "StreamTensor.h"

#if defined(__APPLE__)
#include <eacp/Core/ObjC/AutoReleasePool.h>
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

namespace MRT::EDSL
{
namespace
{
using eacp::GPU::Buffer;
using eacp::GPU::BufferRange;

constexpr auto bins = 480;
constexpr auto fftLength = 960;
constexpr auto frameStep = 480;
constexpr auto stftPerFrame = 4; // STFT frames a codec frame
constexpr auto codebookSize = 1024;
constexpr auto groups = 2;
constexpr auto baseChannels = 32;
constexpr auto baseKernel = 7;
constexpr auto baseHistory = baseKernel - 1;
constexpr auto unitHistory = 2; // every unit conv: a 3-tap stride-1 or 4-tap stride-2 kernel
constexpr auto bottleneckFreq = 5;
constexpr auto flatSize = bottleneckFreq * SpectroStreamEncoder::embeddingSize;

// encoder_0..6 and the bottleneck: the input's frequency bins and channels,
// the stride, the output channels, the group count on the batch axis, and how
// many STFT frames one of its input frames spans.
struct UnitSpec
{
    const char* name;
    int freq;
    int inputChannels, outputChannels;
    int strideTime, strideFreq;
    int batch;
    int timeDivisor;
    bool shortcutConv;

    int kernelTime() const { return std::max(3, 2 * strideTime); }
    int kernelFreq() const { return std::max(3, 2 * strideFreq); }
    bool strided() const { return strideTime != 1 || strideFreq != 1; }
};

constexpr UnitSpec unitSpecs[] = {
    {"encoder_0", 480, 32, 64, 1, 2, groups, 1, true},
    {"encoder_1", 240, 64, 64, 1, 2, groups, 1, false},
    {"encoder_2", 120, 64, 128, 1, 3, groups, 1, true},
    {"encoder_3", 40, 128, 128, 1, 2, groups, 1, false},
    {"encoder_4", 20, 128, 128, 1, 2, groups, 1, false},
    {"encoder_5", 10, 128, 256, 2, 2, groups, 1, true},
    {"encoder_6", 5, 512, 256, 2, 1, 1, 2, true},
    {"bottleneck", 5, 256, 256, 1, 1, 1, 4, false},
};

constexpr auto units = (int) std::size(unitSpecs);
constexpr auto concatUnit = 6; // encoder_6 reads both groups' channels
constexpr auto bottleneckUnit = 7;

// An activation a time kernel reads with its history in front, one buffer:
// [batch][history + frames][freq][channels]. After a chunk the last `history`
// frames are copied to the front (through a scratch buffer, since a kernel's
// input and output must be different buffers), where the next chunk's conv
// reads them before its own frames.
struct ChunkTensor
{
    int batch = 1;
    int history = 0;
    int frames = 1;
    int freq = 1;
    int channels = 1;
    std::unique_ptr<Buffer> buffer;

    ChunkTensor() = default;

    ChunkTensor(eacp::GPU::Device& device, int b, int h, int t, int f, int c)
        : batch(b)
        , history(h)
        , frames(t)
        , freq(f)
        , channels(c)
        , buffer(zeroBuffer(device, count()))
    {
    }

    int time() const { return history + frames; }
    int pixels() const { return freq * channels; }
    int batchStride() const { return time() * pixels(); }
    std::int64_t count() const { return (std::int64_t) batch * batchStride(); }
    std::int64_t historyCount() const { return (std::int64_t) batch * history * pixels(); }

    BufferRange from(std::int64_t firstFloat) const
    {
        return {buffer.get(), firstFloat * floatBytes, (count() - firstFloat) * floatBytes};
    }

    BufferRange whole() const { return from(0); }
    BufferRange fresh() const { return from((std::int64_t) history * pixels()); }
    BufferRange tail() const { return from((std::int64_t) frames * pixels()); }
    ActivationStrides strides() const { return {batchStride(), channels}; }

    void clear()
    {
        auto zeros = Vector<float>();
        zeros.resize((int) count(), 0.f);
        buffer->update(zeros.data(), count() * floatBytes);
    }
};
} // namespace

Vector<float> stftBasis(int fft, int binCount, const Vector<float>& window)
{
    const auto step = fft / 2;
    auto basis = Vector<float>();
    basis.resize(2 * binCount * fft);

    for (auto k = 0; k < binCount; ++k)
    {
        for (auto m = 0; m < fft; ++m)
        {
            // Reduce k * m mod fft first, so the angle is exact before cos/sin.
            auto phase = (double) (((std::int64_t) k * m) % fft) / (double) fft;
            auto angle = 2.0 * std::numbers::pi * phase;
            auto w = (double) window[m];
            auto tap = m / step;
            auto sample = m % step;
            auto at = [&](int part) { return ((2 * k + part) * 2 + tap) * step + sample; };

            basis[at(0)] = (float) (w * std::cos(angle));
            basis[at(1)] = (float) (-w * std::sin(angle));
        }
    }

    return basis;
}

struct SpectroStreamEncoder::State
{
    State(const SafeTensorsFile& weightsToUse, eacp::GPU::Device& deviceToUse, int chunk)
        : weights(weightsToUse)
        , device(deviceToUse)
        , chunkFrames(chunk)
        , stftFrames(chunk * stftPerFrame)
    {
    }

    const SafeTensorsFile& weights;
    eacp::GPU::Device& device;
    const int chunkFrames;
    const int stftFrames;

    Conv2d plain {{}};
    Conv2d activated {{.applyEluToInput = true}};
    Conv2d activatedResidual {{.applyEluToInput = true, .addResidual = true}};
    Conv2d splitPlain {{.splitK = true}};
    Conv2d splitActivated {{.applyEluToInput = true, .splitK = true}};
    Conv2dSplitReduce reduce {false};
    Conv2dSplitReduce reduceResidual {true};
    AvgPool2d pool;
    CopyBlocks copy;
    RvqQuantize quantize;

    ConvWeights stft, base;
    ConvWeights unitConv[units], unitConvA[units], unitShortcut[units];
    ConvWeights last, b1, b2;
    BufferRange codebooks;

    std::unique_ptr<Buffer> stftOut, basis, zeroBias;
    ChunkTensor unitIn[units], unitMid[units];
    std::unique_ptr<Buffer> pooled, shortcutOut, bottleneckOut, lastOut, b1Out;
    std::unique_ptr<Buffer> historyScratch, norms;

    // Sized for the clip, grown as needed.
    std::unique_ptr<Buffer> audio, embeddings, residuals[2], dots, codes;
    std::int64_t audioCapacity = 0, rowCapacity = 0;
    int lastFrames = 0;

    static constexpr std::int64_t partialCapacity = 1 << 21;
    std::unique_ptr<Buffer> partials;
    eacp::GPU::FrameTimings timings;

    ConvWeights load(const std::string& name, int out, int kt, int kf, int in) const
    {
        auto full = "codec.encoder." + name;
        weights.requireShape(full + ".weight", {out, kt, kf, in});
        weights.requireShape(full + ".bias", {out});
        return {weights.range(full + ".weight", device), weights.range(full + ".bias", device)};
    }

    void loadWeights()
    {
        base = load("base_conv", baseChannels, baseKernel, baseKernel, 2);

        for (auto k = 0; k < units; ++k)
        {
            const auto& s = unitSpecs[k];
            unitConv[k] = load(std::string(s.name) + ".conv", s.inputChannels, 3, 3, s.inputChannels);
            unitConvA[k] = load(std::string(s.name) + ".conv_a",
                                s.outputChannels,
                                s.kernelTime(),
                                s.kernelFreq(),
                                s.inputChannels);

            if (s.shortcutConv)
                unitShortcut[k] = load(std::string(s.name) + ".shortcut",
                                       s.outputChannels,
                                       1,
                                       1,
                                       s.inputChannels);
        }

        last = load("output.conv1x1_last", embeddingSize, 1, 1, flatSize);
        b1 = load("output.conv1x1_b1", flatSize, 1, 1, flatSize);
        b2 = load("output.conv1x1_b2", embeddingSize, 1, 1, flatSize);

        weights.requireShape("codec.encoder.rvq.codebooks", {levelCount, codebookSize, embeddingSize});
        codebooks = weights.range("codec.encoder.rvq.codebooks", device);
    }

    void makeBuffers()
    {
        auto& d = device;

        auto window = hannWindow(fftLength);
        auto basisValues = stftBasis(fftLength, bins, window);
        basis = std::make_unique<Buffer>(d.makeBuffer(basisValues.data(),
                                                      (std::int64_t) basisValues.size() * floatBytes,
                                                      eacp::GPU::BufferUsage::Storage));
        stft = {BufferRange::of(*basis), {}};
        zeroBias = zeroBuffer(d, std::max(codebookSize, 2 * bins));
        stftOut = zeroBuffer(d, (std::int64_t) groups * (baseHistory + stftFrames) * 2 * bins);

        auto pooledSize = std::int64_t {0};
        auto shortcutSize = std::int64_t {0};
        auto historySize = std::int64_t {0};

        for (auto k = 0; k < units; ++k)
        {
            const auto& s = unitSpecs[k];
            auto frames = stftFrames / s.timeDivisor;
            unitIn[k] = ChunkTensor(d, s.batch, unitHistory, frames, s.freq, s.inputChannels);
            unitMid[k] = ChunkTensor(d, s.batch, unitHistory, frames, s.freq, s.inputChannels);

            auto outPositions = (std::int64_t) s.batch * (frames / s.strideTime)
                                * (s.freq / s.strideFreq);
            pooledSize = std::max(pooledSize, outPositions * s.inputChannels);
            shortcutSize = std::max(shortcutSize, outPositions * s.outputChannels);
            historySize = std::max(historySize, unitIn[k].historyCount());
        }

        pooled = zeroBuffer(d, pooledSize);
        shortcutOut = zeroBuffer(d, shortcutSize);
        historyScratch = zeroBuffer(d, historySize);
        bottleneckOut = zeroBuffer(d, (std::int64_t) chunkFrames * flatSize);
        lastOut = zeroBuffer(d, (std::int64_t) chunkFrames * embeddingSize);
        b1Out = zeroBuffer(d, (std::int64_t) chunkFrames * flatSize);
        partials = zeroBuffer(d, partialCapacity);

        // modeling.py's precompute_codebook_norms: |row|^2 in f32, in order.
        auto table = weights.data<float>("codec.encoder.rvq.codebooks");
        auto normValues = Vector<float>();
        normValues.resize(levelCount * codebookSize);

        for (auto row = 0; row < levelCount * codebookSize; ++row)
        {
            auto sum = 0.f;

            for (auto i = 0; i < embeddingSize; ++i)
            {
                auto v = table[(std::size_t) row * embeddingSize + (std::size_t) i];
                sum += v * v;
            }

            normValues[row] = sum;
        }

        norms = std::make_unique<Buffer>(d.makeBuffer(normValues.data(),
                                                      (std::int64_t) normValues.size() * floatBytes,
                                                      eacp::GPU::BufferUsage::Storage));
    }

    void prepareKernels()
    {
        for (auto* kernel: {&plain, &activated, &activatedResidual, &splitPlain, &splitActivated})
            kernel->prepare(device);

        reduce.prepare(device);
        reduceResidual.prepare(device);
        pool.prepare(device);
        copy.prepare(device);
        quantize.prepare(device);
    }

    void ensureClipBuffers(std::int64_t audioFloats, std::int64_t rows)
    {
        if (audioFloats > audioCapacity)
        {
            audio = zeroBuffer(device, audioFloats);
            audioCapacity = audioFloats;
        }

        if (rows > rowCapacity)
        {
            embeddings = zeroBuffer(device, rows * embeddingSize);
            residuals[0] = zeroBuffer(device, rows * embeddingSize);
            residuals[1] = zeroBuffer(device, rows * embeddingSize);
            dots = zeroBuffer(device, rows * codebookSize);
            codes = zeroBuffer(device, rows * levelCount);
            rowCapacity = rows;
        }
    }

    static BufferRange all(const Buffer& buffer) { return BufferRange::of(buffer); }

    BufferRange zeroBiasOf(int count) const
    {
        return {zeroBias.get(), 0, (std::int64_t) count * floatBytes};
    }

    // One forward conv: one dispatch, or a split-K dispatch and its reduce
    // where Conv2d::suggestedSplits says the layer has too few threadgroups.
    void dispatchConv(eacp::GPU::ComputePass& pass,
                      Conv2d& kernel,
                      const ConvWeights& w,
                      const BufferRange& input,
                      const BufferRange& output,
                      const BufferRange& residual,
                      const Conv2dShape& shape)
    {
        auto splits = Conv2d::suggestedSplits(shape);

        if (splits > 1)
        {
            auto& split = kernel.options.applyEluToInput ? splitActivated : splitPlain;
            split.setShape(shape, splits);

            if (split.partialCount() <= partialCapacity)
            {
                split.input = input;
                split.weight = w.weight;
                split.output = all(*partials);
                split.dispatch(pass, shape, splits);

                auto& sum = kernel.options.addResidual ? reduceResidual : reduce;
                sum.setFrom(split);
                sum.partials = all(*partials);
                sum.bias = w.bias;
                sum.output = output;

                if (kernel.options.addResidual)
                    sum.residual = residual;

                sum.dispatch(pass);
                return;
            }
        }

        kernel.input = input;
        kernel.weight = w.weight;
        kernel.bias = w.bias;
        kernel.output = output;

        if (residual.isValid())
            kernel.residual = residual;

        kernel.dispatch(pass, shape);
    }

    // The planar audio, [2][blocks][480]: baseHistory blocks of silence in
    // front (the base conv's history of the first chunk is the STFT of
    // silence, which is zero), the clip, then zeros.
    std::int64_t uploadAudio(std::span<const float> interleaved, int frames, int chunks)
    {
        auto blocks = (std::int64_t) baseHistory + (std::int64_t) chunks * stftFrames + 1;
        ensureClipBuffers(groups * blocks * frameStep, (std::int64_t) chunks * chunkFrames);

        auto planar = Vector<float>();
        planar.resize((int) (groups * blocks * frameStep), 0.f);

        // The frames asked for plus one block of lookahead, as far as there is
        // audio.
        auto available = (std::int64_t) interleaved.size() / audioChannels;
        auto wanted = (std::int64_t) frames * samplesPerFrame + frameStep;
        auto samples = std::min(available, wanted);
        auto offset = (std::int64_t) baseHistory * frameStep;

        for (std::int64_t i = 0; i < samples; ++i)
            for (auto c = 0; c < audioChannels; ++c)
                planar[(int) (c * blocks * frameStep + offset + i)] =
                    interleaved[(std::size_t) (i * audioChannels + c)];

        audio->update(planar.data(), (std::int64_t) planar.size() * floatBytes);
        return blocks;
    }

    void carryHistory(eacp::GPU::ComputePass& pass, ChunkTensor& tensor)
    {
        auto block = tensor.history * tensor.pixels();

        copy.input = tensor.tail();
        copy.output = all(*historyScratch);
        copy.dispatch(pass, block, tensor.batch, tensor.batchStride(), block);

        copy.input = all(*historyScratch);
        copy.output = tensor.whole();
        copy.dispatch(pass, block, tensor.batch, block, tensor.batchStride());
    }

    void recordChunk(eacp::GPU::ComputePass& pass, int chunk, std::int64_t blocks)
    {
        // STFT: the frames of this chunk and the baseHistory before them, from
        // their blocks (and one block of lookahead).
        {
            auto shape = Conv2dShape {};
            shape.batch = groups;
            shape.inputTime = stftFrames + baseHistory + 1;
            shape.inputFreq = 1;
            shape.inputChannels = frameStep;
            shape.outputChannels = 2 * bins;
            shape.kernelTime = 2;
            shape.input = {(int) (blocks * frameStep), frameStep};

            auto first = (std::int64_t) chunk * stftFrames * frameStep;
            auto input = BufferRange {audio.get(),
                                      first * floatBytes,
                                      (groups * blocks * frameStep - first) * floatBytes};
            dispatchConv(pass, plain, {stft.weight, zeroBiasOf(2 * bins)}, input, all(*stftOut), {}, shape);
        }

        {
            auto shape = Conv2dShape::spectroStream(
                groups, stftFrames, bins, 2, baseChannels, baseKernel, baseKernel);
            shape.output = unitIn[0].strides();
            dispatchConv(pass, plain, base, all(*stftOut), unitIn[0].fresh(), {}, shape);
        }

        for (auto k = 0; k < units; ++k)
            recordUnit(pass, k);

        // Flatten [T/4][5][256] -> [T/4][1280], then the output convs.
        auto rows = chunkFrames;
        auto out = BufferRange {embeddings.get(),
                                (std::int64_t) chunk * chunkFrames * embeddingSize * floatBytes,
                                (std::int64_t) chunkFrames * embeddingSize * floatBytes};

        dispatchConv(pass,
                     plain,
                     last,
                     all(*bottleneckOut),
                     all(*lastOut),
                     {},
                     Conv2dShape::pointwise(1, rows, 1, flatSize, embeddingSize));
        dispatchConv(pass,
                     activated,
                     b1,
                     all(*bottleneckOut),
                     all(*b1Out),
                     {},
                     Conv2dShape::pointwise(1, rows, 1, flatSize, flatSize));
        dispatchConv(pass,
                     activatedResidual,
                     b2,
                     all(*b1Out),
                     out,
                     all(*lastOut),
                     Conv2dShape::pointwise(1, rows, 1, flatSize, embeddingSize));

        for (auto k = 0; k < units; ++k)
        {
            carryHistory(pass, unitIn[k]);
            carryHistory(pass, unitMid[k]);
        }
    }

    void recordUnit(eacp::GPU::ComputePass& pass, int k)
    {
        const auto& s = unitSpecs[k];
        auto& in = unitIn[k];
        auto& mid = unitMid[k];
        auto frames = in.frames;
        auto outFrames = frames / s.strideTime;
        auto outFreq = s.freq / s.strideFreq;

        // conv2d_3x3 on elu(x), Cin -> Cin.
        {
            auto shape = Conv2dShape::spectroStream(
                s.batch, frames, s.freq, s.inputChannels, s.inputChannels, 3, 3);
            shape.output = mid.strides();
            dispatchConv(pass, activated, unitConv[k], in.whole(), mid.fresh(), {}, shape);
        }

        // The shortcut: average pool when strided, a 1x1 when the channels
        // change, the input itself otherwise.
        auto residual = in.fresh();
        auto residualStrides = in.strides();

        if (s.strided())
        {
            pool.input = in.fresh();
            pool.output = all(*pooled);
            pool.setShape(s.batch,
                          frames,
                          s.freq,
                          s.inputChannels,
                          s.strideTime,
                          s.strideFreq,
                          in.batchStride(),
                          s.inputChannels);
            pool.dispatch(pass);
            residual = all(*pooled);
            residualStrides = {};
        }

        if (s.shortcutConv)
        {
            auto shape = Conv2dShape::pointwise(
                s.batch, outFrames, outFreq, s.inputChannels, s.outputChannels);
            shape.input = residualStrides;
            dispatchConv(pass, plain, unitShortcut[k], residual, all(*shortcutOut), {}, shape);
            residual = all(*shortcutOut);
            residualStrides = {};
        }

        // conv2d_KxK_a on elu(h) at the stride, plus the shortcut, into the
        // next unit's input: encoder_5's two groups side by side in channels
        // (BatchedParallelChannels' CONCAT), the bottleneck's flat.
        auto shape = Conv2dShape {};
        shape.batch = s.batch;
        shape.inputTime = mid.time();
        shape.inputFreq = s.freq;
        shape.inputChannels = s.inputChannels;
        shape.outputChannels = s.outputChannels;
        shape.kernelTime = s.kernelTime();
        shape.kernelFreq = s.kernelFreq();
        shape.strideTime = s.strideTime;
        shape.strideFreq = s.strideFreq;
        auto padding = spectroStreamFreqPadding(s.kernelFreq(), s.strideFreq, 1);
        shape.freqPadLeft = padding.left;
        shape.freqPadRight = padding.right;
        shape.residual = residualStrides;
        assert(shape.outputTime() == outFrames && shape.outputFreq() == outFreq);

        auto output = BufferRange {};

        if (k == bottleneckUnit)
        {
            output = all(*bottleneckOut);
        }
        else if (k + 1 == concatUnit)
        {
            auto& next = unitIn[concatUnit];
            output = next.fresh();
            shape.output = {s.outputChannels, next.channels};
        }
        else
        {
            auto& next = unitIn[k + 1];
            output = next.fresh();
            shape.output = next.strides();
        }

        dispatchConv(pass, activatedResidual, unitConvA[k], mid.whole(), output, residual, shape);
    }

    void recordQuantizer(eacp::GPU::ComputePass& pass, int rows)
    {
        for (auto level = 0; level < levelCount; ++level)
        {
            auto residualIn = level == 0 ? all(*embeddings) : all(*residuals[(level + 1) % 2]);
            auto residualOut = all(*residuals[level % 2]);
            auto table = BufferRange {codebooks.buffer,
                                      codebooks.offset
                                          + (std::int64_t) level * codebookSize * embeddingSize
                                                * floatBytes,
                                      (std::int64_t) codebookSize * embeddingSize * floatBytes};

            dispatchConv(pass,
                         plain,
                         {table, zeroBiasOf(codebookSize)},
                         residualIn,
                         all(*dots),
                         {},
                         Conv2dShape::pointwise(1, rows, 1, embeddingSize, codebookSize));

            quantize.residualIn = residualIn;
            quantize.dots = all(*dots);
            quantize.codebook = table;
            quantize.norms = BufferRange {norms.get(),
                                          (std::int64_t) level * codebookSize * floatBytes,
                                          (std::int64_t) codebookSize * floatBytes};
            quantize.residualOut = residualOut;
            quantize.codes = all(*codes);
            quantize.setShape(embeddingSize, codebookSize, levelCount, level);
            quantize.dispatch(pass, rows);
        }
    }

    std::vector<std::int32_t> encode(std::span<const float> interleaved, int frames)
    {
        lastFrames = std::max(0, frames);

        if (frames <= 0)
            return {};

        auto chunks = (frames + chunkFrames - 1) / chunkFrames;

        for (auto k = 0; k < units; ++k)
        {
            unitIn[k].clear();
            unitMid[k].clear();
        }

        auto blocks = uploadAudio(interleaved, frames, chunks);

#if defined(__APPLE__)
        auto pool = eacp::ObjC::AutoReleasePool {};
#endif

        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute("spectrostream_encoder");

            for (auto chunk = 0; chunk < chunks; ++chunk)
                recordChunk(pass, chunk, blocks);

            recordQuantizer(pass, chunks * chunkFrames);
        }

        commands.commit();
        timings = commands.timings();

        auto values = std::vector<std::uint32_t>((std::size_t) frames * levelCount);
        codes->read(values.data(), (std::int64_t) values.size() * sizeof(std::uint32_t));
        return {values.begin(), values.end()};
    }

    Vector<float> readRange(const Buffer& buffer, std::int64_t firstFloat, std::int64_t count) const
    {
        auto values = Vector<float>();
        values.resize((int) count);
        buffer.read(values.data(), count * floatBytes, firstFloat * floatBytes);
        return values;
    }

    Vector<float> readFresh(const ChunkTensor& tensor) const
    {
        auto values = Vector<float>();
        auto block = (std::int64_t) tensor.frames * tensor.pixels();

        for (auto b = 0; b < tensor.batch; ++b)
        {
            auto part = readRange(*tensor.buffer,
                                  (std::int64_t) b * tensor.batchStride()
                                      + (std::int64_t) tensor.history * tensor.pixels(),
                                  block);

            for (auto i = 0; i < part.size(); ++i)
                values.push_back(part[i]);
        }

        return values;
    }
};

SpectroStreamEncoder::SpectroStreamEncoder(const SafeTensorsFile& weights, int chunkFrames)
    : SpectroStreamEncoder(weights, eacp::GPU::Device::shared(), chunkFrames)
{
}

SpectroStreamEncoder::SpectroStreamEncoder(const SafeTensorsFile& weights,
                                           eacp::GPU::Device& device,
                                           int chunkFrames)
    : state(std::make_unique<State>(weights, device, std::max(1, chunkFrames)))
{
    state->loadWeights();
    state->makeBuffers();
    state->prepareKernels();
}

SpectroStreamEncoder::~SpectroStreamEncoder() = default;

std::vector<std::int32_t> SpectroStreamEncoder::encode(std::span<const float> interleavedStereo,
                                                       int frames)
{
    return state->encode(interleavedStereo, frames);
}

std::vector<std::int32_t> SpectroStreamEncoder::encode(std::span<const float> interleavedStereo)
{
    auto frames = (int) (interleavedStereo.size() / (audioChannels * samplesPerFrame));
    return state->encode(interleavedStereo, frames);
}

Vector<float> SpectroStreamEncoder::readEmbeddings() const
{
    if (state->lastFrames == 0)
        return {};

    return state->readRange(*state->embeddings, 0, (std::int64_t) state->lastFrames * embeddingSize);
}

int SpectroStreamEncoder::getChunkFrames() const
{
    return state->chunkFrames;
}

const eacp::GPU::FrameTimings& SpectroStreamEncoder::lastTimings() const
{
    return state->timings;
}

Vector<float> SpectroStreamEncoder::read(Tap tap) const
{
    const auto& s = *state;

    switch (tap)
    {
        case Tap::Stft:
        {
            auto values = Vector<float>();
            auto per = (std::int64_t) (baseHistory + s.stftFrames) * 2 * bins;

            for (auto g = 0; g < groups; ++g)
            {
                auto part = s.readRange(*s.stftOut,
                                        g * per + (std::int64_t) baseHistory * 2 * bins,
                                        (std::int64_t) s.stftFrames * 2 * bins);

                for (auto i = 0; i < part.size(); ++i)
                    values.push_back(part[i]);
            }

            return values;
        }
        case Tap::BaseConv:
            return s.readFresh(s.unitIn[0]);
        case Tap::Encoder0:
        case Tap::Encoder1:
        case Tap::Encoder2:
        case Tap::Encoder3:
        case Tap::Encoder4:
            return s.readFresh(s.unitIn[(int) tap - (int) Tap::Encoder0 + 1]);
        case Tap::Encoder5:
        {
            // [T/2][5][2 groups x 256] -> [2][T/2][5][256].
            auto interleaved = s.readFresh(s.unitIn[concatUnit]);
            const auto& t = s.unitIn[concatUnit];
            auto half = t.channels / groups;
            auto positions = t.frames * t.freq;
            auto values = Vector<float>();
            values.resize(interleaved.size());

            for (auto g = 0; g < groups; ++g)
                for (auto p = 0; p < positions; ++p)
                    for (auto c = 0; c < half; ++c)
                        values[(g * positions + p) * half + c] =
                            interleaved[p * t.channels + g * half + c];

            return values;
        }
        case Tap::Encoder6:
            return s.readFresh(s.unitIn[bottleneckUnit]);
        case Tap::Bottleneck:
            return s.readRange(*s.bottleneckOut, 0, (std::int64_t) s.chunkFrames * flatSize);
    }

    return {};
}
} // namespace MRT::EDSL
