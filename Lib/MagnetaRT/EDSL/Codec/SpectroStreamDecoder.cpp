#include "SpectroStreamDecoder.h"

#if defined(__APPLE__)
#include <eacp/Core/ObjC/AutoReleasePool.h>
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>

namespace MRT::EDSL
{
namespace
{
using eacp::GPU::Buffer;
using eacp::GPU::BufferRange;

constexpr std::int64_t floatBytes = 4;

std::unique_ptr<Buffer> zeroBuffer(eacp::GPU::Device& device, std::int64_t floats)
{
    auto zeros = Vector<float>();
    zeros.resize((int) floats, 0.f);

    return std::make_unique<Buffer>(device.makeBuffer(
        zeros.data(), floats * floatBytes, eacp::GPU::BufferUsage::Storage));
}

// An activation a time kernel reads with its history in front:
// [batch][history + frames][freq][channels], twice, the buffers swapping each
// call.
struct StreamTensor
{
    int batch = 1;
    int history = 0;
    int frames = 1;
    int freq = 1;
    int channels = 1;
    std::unique_ptr<Buffer> buffers[2];

    StreamTensor() = default;

    StreamTensor(eacp::GPU::Device& device, int b, int h, int t, int f, int c)
        : batch(b)
        , history(h)
        , frames(t)
        , freq(f)
        , channels(c)
    {
        buffers[0] = zeroBuffer(device, count());
        buffers[1] = zeroBuffer(device, count());
    }

    int time() const { return history + frames; }
    int pixels() const { return freq * channels; }
    int batchStride() const { return time() * pixels(); }
    std::int64_t count() const { return (std::int64_t) batch * batchStride(); }

    BufferRange from(int parity, std::int64_t firstFloat) const
    {
        return {buffers[parity].get(),
                firstFloat * floatBytes,
                (count() - firstFloat) * floatBytes};
    }

    BufferRange whole(int parity) const { return from(parity, 0); }

    // Where this call's frames go, batch 0's; batch b is batchStride() on.
    BufferRange fresh(int parity) const
    {
        return from(parity, (std::int64_t) history * pixels());
    }

    // The last `history` frames, which the next call reads first.
    BufferRange tail(int parity) const
    {
        return from(parity, (std::int64_t) frames * pixels());
    }

    ActivationStrides strides() const { return {batchStride(), channels}; }

    void clear()
    {
        auto zeros = Vector<float>();
        zeros.resize((int) count(), 0.f);

        for (auto& buffer: buffers)
            buffer->update(zeros.data(), count() * floatBytes);
    }
};

struct ConvWeights
{
    BufferRange weight;
    BufferRange bias;
};

// decoder_k, from the reversed ratios (2,1) (2,2) (1,2) (1,2) (1,3) (1,2)
// (1,2), resample kernels max(3, 2s), and channels 64 * reversed cumulative
// mults; level 0 carries both groups' channels at batch 1.
struct LevelSpec
{
    int strideTime, strideFreq;
    int inputChannels, outputChannels;
    int freq, frames, batch;
    bool shortcut;

    int kernelTime() const { return std::max(3, 2 * strideTime); }
    int kernelFreq() const { return std::max(3, 2 * strideFreq); }
};

constexpr LevelSpec levelSpecs[] = {
    {2, 1, 512, 1024, 5, 1, 1, true},
    {2, 2, 512, 256, 5, 2, 2, true},
    {1, 2, 256, 256, 10, 4, 2, false},
    {1, 2, 256, 256, 20, 4, 2, false},
    {1, 3, 256, 128, 40, 4, 2, true},
    {1, 2, 128, 128, 120, 4, 2, false},
    {1, 2, 128, 64, 240, 4, 2, true},
};

constexpr auto levels = 7;
constexpr auto bins = 480;
constexpr auto fftLength = 960;
constexpr auto frameStep = 480;
constexpr auto stftFrames = 4;
constexpr auto lookaheadFrames = 4;
constexpr auto outputConvHistory = 6;

struct Stage
{
    const char* name;
    std::function<void(eacp::GPU::ComputePass&)> record;
};
} // namespace

struct SpectroStreamDecoder::State
{
    State(const SafeTensorsFile& weightsToUse, eacp::GPU::Device& deviceToUse)
        : weights(weightsToUse)
        , device(deviceToUse)
    {
    }

    const SafeTensorsFile& weights;
    eacp::GPU::Device& device;

    Conv2d plain {{}};
    Conv2d activated {{.applyEluToInput = true}};
    Conv2d activatedResidual {{.applyEluToInput = true, .addResidual = true}};
    Conv2d transposed {{.kind = ConvKind::Transposed, .applyEluToInput = true}};
    Conv2d splitPlain {{.splitK = true}};
    Conv2d splitActivated {{.applyEluToInput = true, .splitK = true}};
    Conv2d splitTransposed {
        {.kind = ConvKind::Transposed, .applyEluToInput = true, .splitK = true}};
    Conv2dSplitReduce reduce {false};
    Conv2dSplitReduce reduceResidual {true};
    RvqDequantize rvq;
    InverseStftFrames istft;
    OverlapAdd overlapAdd;
    CopyBlocks copy;

    ConvWeights first, b1, b2, unitA, unit;
    ConvWeights convT[levels], conv[levels], shortcut[levels];
    ConvWeights output;
    BufferRange codebooks;

    std::unique_ptr<Buffer> codes, embedding, firstOut, b1Out;
    StreamTensor inputOut, unitAOut;
    StreamTensor unitIn[levels]; // decoder_k's input; unitIn[0] is input_unit's output
    StreamTensor convTOut[levels];
    StreamTensor outputIn;
    std::unique_ptr<Buffer> shortcutOut[levels];
    std::unique_ptr<Buffer> spectrogram, frames, silentFrames, audio, basis;
    std::unique_ptr<Buffer> overlapState[2];

    // Every split layer's partials, one after another in the pass; the largest
    // (decoder_1's transposed conv) needs about 0.66M floats.
    static constexpr std::int64_t partialCapacity = 1 << 21;
    std::unique_ptr<Buffer> partials;
    bool splitK = true;
    float outputGain = 1.f;
    float outputLimit = OverlapAdd::noLimit;
    bool quantizeOutput = false;

    int parity = 0;
    int lastParity = 0;
    int lookaheadRemaining = lookaheadFrames;
    bool perLayerPasses = false;
    eacp::GPU::FrameTimings timings;

    ConvWeights load(const std::string& name, int out, int kt, int kf, int in) const
    {
        weights.requireShape(name + ".weight", {out, kt, kf, in});
        weights.requireShape(name + ".bias", {out});
        return {weights.range(name + ".weight", device), weights.range(name + ".bias", device)};
    }

    void loadWeights()
    {
        weights.requireShape("codec.rvq.codebooks", {64, 1024, 256});
        codebooks = weights.range("codec.rvq.codebooks", device);

        first = load("codec.input.conv1x1_first", 2560, 1, 1, 256);
        b1 = load("codec.input.conv1x1_b1", 2560, 1, 1, 256);
        b2 = load("codec.input.conv1x1_b2", 2560, 1, 1, 2560);
        unitA = load("codec.input_unit.conv_a", 512, 3, 3, 512);
        unit = load("codec.input_unit.conv", 512, 3, 3, 512);

        for (auto k = 0; k < levels; ++k)
        {
            const auto& s = levelSpecs[k];
            auto prefix = "codec.decoder_" + std::to_string(k);

            convT[k] = load(prefix + ".convT",
                            s.outputChannels,
                            s.kernelTime(),
                            s.kernelFreq(),
                            s.inputChannels);
            conv[k] = load(prefix + ".conv", s.outputChannels, 3, 3, s.outputChannels);

            if (s.shortcut)
                shortcut[k] =
                    load(prefix + ".shortcut", s.outputChannels, 1, 1, s.inputChannels);
        }

        output = load("codec.output.conv", 2, 7, 7, 64);
    }

    void makeBuffers()
    {
        auto& d = device;
        codes = std::make_unique<Buffer>(
            d.makeBuffer((std::int64_t) sizeof(std::uint32_t) * levelCount));
        embedding = zeroBuffer(d, 256);
        firstOut = zeroBuffer(d, 2560);
        b1Out = zeroBuffer(d, 2560);

        inputOut = StreamTensor(d, 1, 2, 1, 5, 512);
        unitAOut = StreamTensor(d, 1, 2, 1, 5, 512);

        for (auto k = 0; k < levels; ++k)
        {
            const auto& s = levelSpecs[k];
            auto history = causalTransposeHistory(s.kernelTime(), s.strideTime, 1);

            // Level 1 reads level 0's single 1024-channel batch as two groups.
            unitIn[k] = k == 1
                            ? StreamTensor(d, 1, history, s.frames, s.freq, 2 * s.inputChannels)
                            : StreamTensor(d, s.batch, history, s.frames, s.freq, s.inputChannels);

            convTOut[k] = StreamTensor(d,
                                       s.batch,
                                       2,
                                       s.frames * s.strideTime,
                                       s.freq * s.strideFreq,
                                       s.outputChannels);

            if (s.shortcut)
                shortcutOut[k] = zeroBuffer(
                    d, (std::int64_t) s.batch * s.frames * s.freq * s.outputChannels);
        }

        outputIn = StreamTensor(d, 2, outputConvHistory, stftFrames, bins, 64);

        spectrogram = zeroBuffer(d, stftFrames * bins * 4);
        frames = zeroBuffer(d, stftFrames * audioChannels * fftLength);
        silentFrames = zeroBuffer(d, stftFrames * audioChannels * fftLength);
        audio = zeroBuffer(d, samplesPerFrame * audioChannels);
        partials = zeroBuffer(d, partialCapacity);
        overlapState[0] = zeroBuffer(d, (fftLength - frameStep) * audioChannels);
        overlapState[1] = zeroBuffer(d, (fftLength - frameStep) * audioChannels);

        auto window = inverseStftWindow(fftLength, frameStep);
        auto basisValues = inverseStftBasis(fftLength, fftLength, bins, 0, window);
        basis = std::make_unique<Buffer>(d.makeBuffer(
            basisValues.data(),
            (std::int64_t) basisValues.size() * floatBytes,
            eacp::GPU::BufferUsage::Storage));
    }

    void prepareKernels()
    {
        for (auto* kernel: {&plain,
                            &activated,
                            &activatedResidual,
                            &transposed,
                            &splitPlain,
                            &splitActivated,
                            &splitTransposed})
            kernel->prepare(device);

        reduce.prepare(device);
        reduceResidual.prepare(device);

        rvq.prepare(device);
        istft.prepare(device);
        overlapAdd.prepare(device);
        copy.prepare(device);
    }

    // Every tensor whose history a time kernel reads.
    Vector<StreamTensor*> streamTensors()
    {
        auto all = Vector<StreamTensor*>();
        all.add(&inputOut);
        all.add(&unitAOut);

        for (auto k = 0; k < levels; ++k)
        {
            all.add(&unitIn[k]);
            all.add(&convTOut[k]);
        }

        all.add(&outputIn);
        return all;
    }

    void reset()
    {
        for (auto* tensor: streamTensors())
            tensor->clear();

        auto zeros = Vector<float>();
        zeros.resize((fftLength - frameStep) * audioChannels, 0.f);

        for (auto& buffer: overlapState)
            buffer->update(zeros.data(), (std::int64_t) zeros.size() * floatBytes);

        parity = 0;
        lastParity = 0;
        lookaheadRemaining = lookaheadFrames;
    }

    static BufferRange all(const Buffer& buffer) { return BufferRange::of(buffer); }

    Conv2d& splitVariant(const Conv2d& kernel)
    {
        if (kernel.options.kind == ConvKind::Transposed)
            return splitTransposed;

        return kernel.options.applyEluToInput ? splitActivated : splitPlain;
    }

    // One conv layer: as one dispatch, or, where Conv2d::suggestedSplits
    // says the layer is too few threadgroups for the machine, as a split-K
    // dispatch into the partials and a reduce that applies the bias, the
    // residual and the output strides.
    template <typename Shape>
    void dispatchConv(eacp::GPU::ComputePass& pass,
                      Conv2d& kernel,
                      const ConvWeights& w,
                      const BufferRange& input,
                      const BufferRange& output,
                      const BufferRange& residual,
                      const Shape& shape)
    {
        auto splits = splitK ? Conv2d::suggestedSplits(shape) : 1;

        if (splits > 1)
        {
            auto& split = splitVariant(kernel);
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

    Vector<Stage> stages(bool masked)
    {
        auto p = parity;
        auto list = Vector<Stage>();

        list.add({"rvq",
                  [this](auto& pass)
                  {
                      rvq.codes = *codes;
                      rvq.table = codebooks;
                      rvq.output = *embedding;
                      rvq.setShape(levelCount, levelCount, 1024, 256);
                      rvq.dispatch(pass, 1);
                  }});

        list.add({"input",
                  [this, p](auto& pass)
                  {
                      auto pointwise = Conv2dShape::pointwise(1, 1, 1, 256, 2560);
                      dispatchConv(pass, plain, first, all(*embedding), all(*firstOut), {}, pointwise);
                      dispatchConv(pass, plain, b1, all(*embedding), all(*b1Out), {}, pointwise);

                      auto wide = Conv2dShape::pointwise(1, 1, 1, 2560, 2560);
                      dispatchConv(pass,
                                   activatedResidual,
                                   b2,
                                   all(*b1Out),
                                   inputOut.fresh(p),
                                   all(*firstOut),
                                   wide);
                  }});

        list.add({"input_unit",
                  [this, p](auto& pass)
                  {
                      auto shape = Conv2dShape::spectroStream(1, 1, 5, 512, 512, 3, 3);
                      dispatchConv(pass, activated, unitA, inputOut.whole(p), unitAOut.fresh(p), {}, shape);

                      shape.residual = inputOut.strides();
                      dispatchConv(pass,
                                   activatedResidual,
                                   unit,
                                   unitAOut.whole(p),
                                   unitIn[0].fresh(p),
                                   inputOut.fresh(p),
                                   shape);
                  }});

        static const char* levelNames[] = {
            "decoder_0", "decoder_1", "decoder_2", "decoder_3", "decoder_4", "decoder_5", "decoder_6"};

        for (auto k = 0; k < levels; ++k)
            list.add({levelNames[k], [this, p, k](auto& pass) { recordLevel(pass, k, p); }});

        list.add({"output",
                  [this, p](auto& pass)
                  {
                      auto shape = Conv2dShape::spectroStream(2, stftFrames, bins, 64, 2, 7, 7);
                      shape.output = {.batch = 2, .pixel = 4};
                      dispatchConv(pass, activated, output, outputIn.whole(p), all(*spectrogram), {}, shape);
                  }});

        list.add({"istft",
                  [this, p, masked](auto& pass)
                  {
                      if (!masked)
                      {
                          istft.input = *spectrogram;
                          istft.basis = *basis;
                          istft.frames = *frames;
                          istft.setShape(bins, audioChannels, fftLength);
                          istft.dispatch(pass, stftFrames);
                      }

                      // Lookahead: the masked frames never reach the overlap-add.
                      overlapAdd.frames = masked ? *silentFrames : *frames;
                      overlapAdd.stateIn = *overlapState[p];
                      overlapAdd.stateOut = *overlapState[1 - p];
                      overlapAdd.output = *audio;
                      overlapAdd.setShape(stftFrames, audioChannels, fftLength, frameStep);
                      overlapAdd.setOutputStage(outputGain, quantizeOutput, outputLimit);
                      overlapAdd.dispatch(pass);
                  }});

        list.add({"history",
                  [this, p](auto& pass)
                  {
                      for (auto* tensor: streamTensors())
                      {
                          if (tensor->history == 0)
                              continue;

                          copy.input = tensor->tail(p);
                          copy.output = tensor->whole(1 - p);
                          copy.dispatch(pass,
                                        tensor->history * tensor->pixels(),
                                        tensor->batch,
                                        tensor->batchStride(),
                                        tensor->batchStride());
                      }
                  }});

        return list;
    }

    void recordLevel(eacp::GPU::ComputePass& pass, int k, int p)
    {
        const auto& s = levelSpecs[k];
        auto& in = unitIn[k];
        auto& mid = convTOut[k];
        auto& next = k + 1 < levels ? unitIn[k + 1] : outputIn;

        // How decoder_k reads its input: level 1 takes level 0's one batch of
        // 1024 channels as two groups of 512 (BatchedParallelChannels' split),
        // every other level its own [batch][time][freq][channel].
        auto inputStrides = k == 1 ? ActivationStrides {s.inputChannels, 2 * s.inputChannels}
                                   : in.strides();

        auto residual = BufferRange {};
        auto residualStrides = ActivationStrides {};

        if (s.shortcut)
        {
            auto shape = Conv2dShape::pointwise(
                s.batch, s.frames, s.freq, s.inputChannels, s.outputChannels);
            shape.input = inputStrides;
            dispatchConv(pass, plain, shortcut[k], in.fresh(p), all(*shortcutOut[k]), {}, shape);
            residual = all(*shortcutOut[k]);
        }
        else
        {
            residual = in.fresh(p);
            residualStrides = in.strides();
        }

        auto up = ConvTranspose2dShape::spectroStream(s.batch,
                                                      s.frames,
                                                      s.freq,
                                                      s.inputChannels,
                                                      s.outputChannels,
                                                      s.kernelTime(),
                                                      s.kernelFreq(),
                                                      s.strideTime,
                                                      s.strideFreq);
        assert(up.inputTime == in.time());
        up.input = k == 1 ? inputStrides : ActivationStrides {};
        up.output = mid.strides();
        dispatchConv(pass, transposed, convT[k], in.whole(p), mid.fresh(p), {}, up);

        auto shape = Conv2dShape::spectroStream(s.batch,
                                                s.frames * s.strideTime,
                                                s.freq * s.strideFreq,
                                                s.outputChannels,
                                                s.outputChannels,
                                                3,
                                                3);
        assert(shape.inputTime == mid.time());
        shape.output = next.strides();
        shape.residual = residualStrides;
        shape.residualTimeRate = s.strideTime;
        shape.residualFreqRate = s.strideFreq;
        dispatchConv(pass, activatedResidual, conv[k], mid.whole(p), next.fresh(p), residual, shape);
    }

    void decode(std::span<const std::int32_t> codeValues, std::span<float> samples)
    {
        assert(codeValues.size() >= (std::size_t) levelCount);
        assert(samples.size() >= (std::size_t) (samplesPerFrame * audioChannels));

        std::uint32_t values[levelCount];

        for (auto i = 0; i < levelCount; ++i)
            values[i] = (std::uint32_t) codeValues[(std::size_t) i];

        codes->update(values, sizeof(values));

        // The command buffer, its encoders and its timestamp samples are
        // Objective-C objects on Metal, autoreleased: without a pool of this
        // call's own they pile up until the caller's loop drains, and Metal
        // stops handing out counter sample buffers long before that.
#if defined(__APPLE__)
        auto pool = eacp::ObjC::AutoReleasePool {};
#endif

        auto masked = lookaheadRemaining >= stftFrames;
        auto list = stages(masked);
        auto commands = device.makeCommandBuffer();

        if (perLayerPasses)
        {
            for (auto& stage: list)
            {
                auto pass = commands.beginCompute(stage.name);
                stage.record(pass);
            }
        }
        else
        {
            auto pass = commands.beginCompute("spectrostream");

            for (auto& stage: list)
                stage.record(pass);
        }

        commands.commit();
        timings = commands.timings();

        audio->read(samples.data(), (std::int64_t) samplesPerFrame * audioChannels * floatBytes);

        lookaheadRemaining = std::max(0, lookaheadRemaining - stftFrames);
        lastParity = parity;
        parity = 1 - parity;
    }

    Vector<float> readRange(const Buffer& buffer, std::int64_t firstFloat, std::int64_t count) const
    {
        auto values = Vector<float>();
        values.resize((int) count);
        buffer.read(values.data(), count * floatBytes, firstFloat * floatBytes);
        return values;
    }

    Vector<float> readFresh(const StreamTensor& tensor) const
    {
        auto values = Vector<float>();
        auto block = (std::int64_t) tensor.frames * tensor.pixels();

        for (auto b = 0; b < tensor.batch; ++b)
        {
            auto part = readRange(*tensor.buffers[lastParity],
                                  (std::int64_t) b * tensor.batchStride()
                                      + (std::int64_t) tensor.history * tensor.pixels(),
                                  block);

            for (auto i = 0; i < part.size(); ++i)
                values.push_back(part[i]);
        }

        return values;
    }
};

SpectroStreamDecoder::SpectroStreamDecoder(const SafeTensorsFile& weights)
    : SpectroStreamDecoder(weights, eacp::GPU::Device::shared())
{
}

SpectroStreamDecoder::SpectroStreamDecoder(const SafeTensorsFile& weights,
                                           eacp::GPU::Device& device)
    : state(std::make_unique<State>(weights, device))
{
    state->loadWeights();
    state->makeBuffers();
    state->prepareKernels();
}

SpectroStreamDecoder::~SpectroStreamDecoder() = default;

void SpectroStreamDecoder::reset()
{
    state->reset();
}

void SpectroStreamDecoder::decode(std::span<const std::int32_t> codes, std::span<float> audio)
{
    state->decode(codes, audio);
}

void SpectroStreamDecoder::setPerLayerPasses(bool shouldSplit)
{
    state->perLayerPasses = shouldSplit;
}

void SpectroStreamDecoder::setOutputStage(float gain, bool quantizeToInt16, float limit)
{
    state->outputGain = gain;
    state->outputLimit = limit;
    state->quantizeOutput = quantizeToInt16;
}

void SpectroStreamDecoder::setSplitK(bool shouldSplit)
{
    state->splitK = shouldSplit;
}

const eacp::GPU::FrameTimings& SpectroStreamDecoder::lastTimings() const
{
    return state->timings;
}

void SpectroStreamDecoder::toInt16(std::span<const float> audio, std::span<std::int16_t> pcm)
{
    for (std::size_t i = 0; i < audio.size() && i < pcm.size(); ++i)
    {
        // Two statements, so the multiply and the subtract round separately
        // as they do in MLX rather than being contracted into one fma.
        auto clipped = std::clamp(0.5f * audio[i], -1.f, 1.f);
        auto scaled = 32767.5f * clipped;
        auto shifted = scaled - 0.5f;
        pcm[i] = (std::int16_t) std::nearbyint(shifted);
    }
}

Vector<float> SpectroStreamDecoder::read(Tap tap) const
{
    const auto& s = *state;

    switch (tap)
    {
        case Tap::Rvq:
            return s.readRange(*s.embedding, 0, 256);
        case Tap::Input:
            return s.readFresh(s.inputOut);
        case Tap::InputUnit:
            return s.readFresh(s.unitIn[0]);
        case Tap::Decoder0:
            return s.readFresh(s.unitIn[1]);
        case Tap::Decoder1:
        case Tap::Decoder2:
        case Tap::Decoder3:
        case Tap::Decoder4:
        case Tap::Decoder5:
        {
            auto level = (int) tap - (int) Tap::Decoder1 + 1;
            return s.readFresh(s.unitIn[level + 1]);
        }
        case Tap::Decoder6:
            return s.readFresh(s.outputIn);
        case Tap::Output:
            return s.readRange(*s.spectrogram, 0, stftFrames * bins * 4);
        case Tap::Audio:
            return s.readRange(*s.audio, 0, samplesPerFrame * audioChannels);
    }

    return {};
}
} // namespace MRT::EDSL
