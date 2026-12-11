#include "CodecTestSupport.h"

#include <algorithm>
#include <memory>
#include <variant>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
// Every convolution of one SpectroStream decoder step (one token frame in,
// four STFT frames out), at mrt2's sizes, with random weights: what the
// decoder will dispatch, timed layer by layer. Not a correctness check — the
// other suites are — but each layer still has to build and run.
//
// The layers, from spectrostream_decoder_config (modeling.py:717-918) with
// stft_spectrostream_40ms_generic_48khz_stereo_config (modeling.py:1309-1357):
// base depth 64 x prod(mults) = 512 channels over 480 / 96 = 5 bins; the
// reversed ratios (2,1) (2,2) (1,2) (1,2) (1,3) (1,2) (1,2) with resample
// kernels max(3, 2s); the channels split into two groups after decoder_0, so
// everything after it runs at batch 2 with shared weights.
struct Layer
{
    const char* name;
    std::variant<Conv2dShape, ConvTranspose2dShape> shape;
    Conv2dOptions options;
};

Conv2dShape withResidual(Conv2dShape shape, int rt, int rf)
{
    shape.residualTimeRate = rt;
    shape.residualFreqRate = rf;
    return shape;
}

Vector<Layer> decoderLayers()
{
    using S = Conv2dShape;
    using T = ConvTranspose2dShape;

    constexpr auto elu = Conv2dOptions {.applyEluToInput = true};
    constexpr auto eluResidual = Conv2dOptions {.applyEluToInput = true, .addResidual = true};
    constexpr auto plain = Conv2dOptions {};
    constexpr auto residual = Conv2dOptions {.addResidual = true};
    constexpr auto eluTransposed =
        Conv2dOptions {.kind = ConvKind::Transposed, .applyEluToInput = true};

    auto layers = Vector<Layer>();

    // input_layer: first(x) + b2(elu(b1(x))), 256 -> 2560 = 5 x 512.
    layers.add({"input conv1x1_first 256->2560", S::pointwise(1, 1, 1, 256, 2560), plain});
    layers.add({"input conv1x1_b1 256->2560", S::pointwise(1, 1, 1, 256, 2560), plain});
    layers.add({"input conv1x1_b2 2560->2560 +res",
                withResidual(S::pointwise(1, 1, 1, 2560, 2560), 1, 1),
                {.applyEluToInput = true, .addResidual = true}});

    // input_layers_residual_unit: two 3x3 512 -> 512 at [1, 5].
    layers.add({"in_unit 3x3_a 512 [1,5]", S::spectroStream(1, 1, 5, 512, 512, 3, 3), elu});
    layers.add({"in_unit 3x3 512 [1,5] +res",
                withResidual(S::spectroStream(1, 1, 5, 512, 512, 3, 3), 1, 1),
                eluResidual});

    // decoder_0: (2,1), 512 -> 1024 (two groups' worth), [1,5] -> [2,5].
    layers.add({"dec0 shortcut 1x1 512->1024", S::pointwise(1, 1, 5, 512, 1024), plain});
    layers.add({"dec0 convT 4x3 /(2,1) 512->1024",
                T::spectroStream(1, 1, 5, 512, 1024, 4, 3, 2, 1),
                eluTransposed});
    layers.add({"dec0 3x3 1024 [2,5] +res",
                withResidual(S::spectroStream(1, 2, 5, 1024, 1024, 3, 3), 2, 1),
                eluResidual});

    // decoder_1: (2,2), 512 -> 256 per group, [2,5] -> [4,10].
    layers.add({"dec1 shortcut 1x1 512->256 x2", S::pointwise(2, 2, 5, 512, 256), plain});
    layers.add({"dec1 convT 4x4 /(2,2) 512->256 x2",
                T::spectroStream(2, 2, 5, 512, 256, 4, 4, 2, 2),
                eluTransposed});
    layers.add({"dec1 3x3 256 [4,10] x2 +res",
                withResidual(S::spectroStream(2, 4, 10, 256, 256, 3, 3), 2, 2),
                eluResidual});

    // decoder_2, decoder_3: (1,2), 256 -> 256, identity shortcut upsampled.
    for (const auto freq: {10, 20})
    {
        auto name2 = freq == 10 ? "dec2 convT 3x4 /(1,2) 256 [4,10]x2"
                                : "dec3 convT 3x4 /(1,2) 256 [4,20]x2";
        auto name3 = freq == 10 ? "dec2 3x3 256 [4,20] x2 +res" : "dec3 3x3 256 [4,40] x2 +res";

        layers.add({name2, T::spectroStream(2, 4, freq, 256, 256, 3, 4, 1, 2), eluTransposed});
        layers.add({name3,
                    withResidual(S::spectroStream(2, 4, freq * 2, 256, 256, 3, 3), 1, 2),
                    eluResidual});
    }

    // decoder_4: (1,3), 256 -> 128, [4,40] -> [4,120].
    layers.add({"dec4 shortcut 1x1 256->128 x2", S::pointwise(2, 4, 40, 256, 128), plain});
    layers.add({"dec4 convT 3x6 /(1,3) 256->128 x2",
                T::spectroStream(2, 4, 40, 256, 128, 3, 6, 1, 3),
                eluTransposed});
    layers.add({"dec4 3x3 128 [4,120] x2 +res",
                withResidual(S::spectroStream(2, 4, 120, 128, 128, 3, 3), 1, 3),
                eluResidual});

    // decoder_5: (1,2), 128 -> 128, [4,120] -> [4,240].
    layers.add({"dec5 convT 3x4 /(1,2) 128 x2",
                T::spectroStream(2, 4, 120, 128, 128, 3, 4, 1, 2),
                eluTransposed});
    layers.add({"dec5 3x3 128 [4,240] x2 +res",
                withResidual(S::spectroStream(2, 4, 240, 128, 128, 3, 3), 1, 2),
                eluResidual});

    // decoder_6: (1,2), 128 -> 64, [4,240] -> [4,480].
    layers.add({"dec6 shortcut 1x1 128->64 x2", S::pointwise(2, 4, 240, 128, 64), plain});
    layers.add({"dec6 convT 3x4 /(1,2) 128->64 x2",
                T::spectroStream(2, 4, 240, 128, 64, 3, 4, 1, 2),
                eluTransposed});
    layers.add({"dec6 3x3 64 [4,480] x2 +res",
                withResidual(S::spectroStream(2, 4, 480, 64, 64, 3, 3), 1, 2),
                eluResidual});

    // output_layer: ELU -> 7x7, 64 -> 2 per group, concatenated into 4.
    auto output = S::spectroStream(2, 4, 480, 64, 2, 7, 7);
    output.output = {.batch = 2, .pixel = 4};
    layers.add({"output 7x7 64->2 x2", output, elu});

    (void) residual;
    return layers;
}

struct Sizes
{
    int input = 0;
    int weight = 0;
    int outputChannels = 0;
    int output = 0;
    int residual = 0;
};

Sizes sizesOf(const Conv2dShape& s)
{
    auto outputCount = s.batch * s.outputTime() * s.outputFreq() * s.outputChannels;

    if (s.output.pixel != 0)
        outputCount = s.batch * s.outputTime() * s.outputFreq() * s.output.pixel;

    return {s.batch * s.inputTime * s.inputFreq * s.inputChannels,
            s.outputChannels * s.kernelTime * s.kernelFreq * s.inputChannels,
            s.outputChannels,
            outputCount,
            s.batch * (s.outputTime() / s.residualTimeRate) * (s.outputFreq() / s.residualFreqRate)
                * s.outputChannels};
}

Sizes sizesOf(const ConvTranspose2dShape& s)
{
    return {s.batch * s.inputTime * s.inputFreq * s.inputChannels,
            s.outputChannels * s.kernelTime * s.kernelFreq * s.inputChannels,
            s.outputChannels,
            s.batch * s.outputTime * s.outputFreq * s.outputChannels,
            s.batch * (s.outputTime / s.residualTimeRate) * (s.outputFreq / s.residualFreqRate)
                * s.outputChannels};
}

double flopsOf(const Layer& layer)
{
    return std::visit(
        [](const auto& s)
        {
            auto sizes = sizesOf(s);
            auto positions = (double) sizes.output / std::max(1, sizes.outputChannels);

            if constexpr (std::is_same_v<std::decay_t<decltype(s)>, Conv2dShape>)
                positions = (double) s.batch * s.outputTime() * s.outputFreq();

            return 2.0 * positions * sizes.weight;
        },
        layer.shape);
}
} // namespace

auto tDecoderTimings = test("EDSL/Codec/decoderLayerTimings") = []
{
    if (!hasDevice())
        return;

    auto& device = eacp::GPU::Device::shared();
    auto layers = decoderLayers();

    // One kernel per option set, shared by the layers that use it.
    auto kernels = Vector<std::unique_ptr<Conv2d>>();
    auto kernelFor = [&](Conv2dOptions options) -> Conv2d&
    {
        for (auto& kernel: kernels)
            if (kernel->options.kind == options.kind
                && kernel->options.applyEluToInput == options.applyEluToInput
                && kernel->options.addResidual == options.addResidual)
                return *kernel;

        kernels.add(std::make_unique<Conv2d>(options));
        kernels.back()->prepare();
        return *kernels.back();
    };

    struct Bound
    {
        eacp::GPU::Buffer input, weight, bias, residual, output;
    };

    auto buffers = Vector<std::unique_ptr<Bound>>();
    auto seed = 5000u;

    for (const auto& layer: layers)
    {
        auto sizes = std::visit([](const auto& s) { return sizesOf(s); }, layer.shape);
        auto inner = (float) sizes.weight / (float) sizes.outputChannels;

        buffers.add(std::make_unique<Bound>(Bound {
            storageOf(spreadValues(sizes.input, seed, 1.f)),
            storageOf(spreadValues(sizes.weight, seed + 1u, 1.f / std::sqrt(inner))),
            storageOf(spreadValues(sizes.outputChannels, seed + 2u, 0.1f)),
            storageOf(spreadValues(std::max(1, sizes.residual), seed + 3u, 1.f)),
            outputFor(sizes.output)}));
        seed += 4u;
    }

    constexpr auto repeats = 8;
    auto best = Vector<double>();
    best.resize(layers.size(), 1e9);

    for (auto r = 0; r < repeats; ++r)
    {
        auto commands = device.makeCommandBuffer();

        for (auto i = 0; i < layers.size(); ++i)
        {
            auto& layer = layers[i];
            auto& kernel = kernelFor(layer.options);
            auto& bound = *buffers[i];

            kernel.input = bound.input;
            kernel.weight = bound.weight;
            kernel.bias = bound.bias;
            kernel.residual = bound.residual;
            kernel.output = bound.output;
            check(kernel.isValid());

            auto pass = commands.beginCompute(layer.name);
            std::visit([&](const auto& s) { kernel.dispatch(pass, s); }, layer.shape);
        }

        commands.commit();

        const auto& timings = commands.timings();

        for (auto i = 0; i < timings.passes.size() && i < layers.size(); ++i)
            best[i] = std::min(best[i], timings.passes[i].milliseconds);
    }

    auto total = 0.0;
    std::printf("    %-40s %9s %9s\n", "layer (best of 8)", "ms", "GFLOP/s");

    for (auto i = 0; i < layers.size(); ++i)
    {
        total += best[i];
        std::printf("    %-40s %9.4f %9.1f\n",
                    layers[i].name,
                    best[i],
                    flopsOf(layers[i]) / (best[i] * 1e-3) / 1e9);
    }

    std::printf("    %-40s %9.4f\n", "total, one token frame", total);
};
