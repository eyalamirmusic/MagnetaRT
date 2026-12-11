#include "Harness.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

// GPU timings of the LM kernels at the model's shapes. Off by default (it is a
// measurement, not a check): MAGNETA_BENCH=1 EDSLTests --test-group EDSL/LM/Bench
namespace
{
bool benchEnabled()
{
    auto* flag = std::getenv("MAGNETA_BENCH");
    return flag != nullptr && flag[0] != '\0' && flag[0] != '0' && hasDevice();
}

constexpr auto repeats = 400;

// Microseconds per dispatch: `repeats` dispatches back to back in one serial
// pass, timed by the wall clock around commit() (which waits), best of five
// command buffers. The submit and wait are a few tens of microseconds spread
// over the repeats. (Pass timestamps would be sharper, but after a few dozen
// timed command buffers eacp's timings() came back empty here, so the wall
// clock is what every row uses.) record(pass, i) records dispatch i.
template <typename Record>
double microsecondsPerDispatch(Record&& record)
{
    auto best = 1e30;

    for (auto attempt = 0; attempt < 5; ++attempt)
    {
        auto commands = eacp::GPU::Device::shared().makeCommandBuffer();

        {
            auto pass = commands.beginCompute();

            for (auto i = 0; i < repeats; ++i)
                record(pass, i);
        }

        auto start = std::chrono::steady_clock::now();
        commands.commit();
        auto elapsed = std::chrono::duration<double, std::micro>(
                           std::chrono::steady_clock::now() - start)
                           .count();

        best = std::min(best, elapsed / repeats);
    }

    return best;
}

eacp::GPU::Buffer bufferOf(const Vector<float>& values)
{
    return storageOf(values);
}

struct MatVecShape
{
    const char* name;
    int columns;
    int rows; // rows of W
    int rowCount; // rows computed
};

void benchMatVec(const MatVecShape& shape, MatVec::Weights weights, int rowsPerSimd, int simdGroups)
{
    auto& device = eacp::GPU::Device::shared();
    const auto affine = weights == MatVec::Weights::Affine8;

    // Enough distinct copies of W that rotating through them streams from
    // DRAM rather than from the system-level cache.
    const auto weightBytes = (double) shape.rows * shape.columns * (affine ? 1.0 : 2.0);
    const auto copies = std::max(2, (int) (256e6 / weightBytes));

    auto values = spreadValues(shape.rows * shape.columns, 7u, 0.5f);
    auto words = Vector<float>();
    auto scaleWords = Vector<float>();
    auto biasWords = Vector<float>();

    if (affine)
    {
        auto matrix = quantizeAffine8(values, shape.rows, shape.columns);
        words = asFloatWords(matrix.words);
        scaleWords = asFloatWords(matrix.scales);
        biasWords = asFloatWords(matrix.biases);
    }
    else
    {
        words = asFloatWords(toBFloat16(values, shape.rows, shape.columns).values);
        scaleWords = filledWith(4, 0.f);
        biasWords = filledWith(4, 0.f);
    }

    auto weightBuffers = std::vector<eacp::GPU::Buffer>();
    auto scaleBuffers = std::vector<eacp::GPU::Buffer>();
    auto biasBuffers = std::vector<eacp::GPU::Buffer>();

    for (auto i = 0; i < copies; ++i)
    {
        weightBuffers.push_back(bufferOf(words));
        scaleBuffers.push_back(bufferOf(scaleWords));
        biasBuffers.push_back(bufferOf(biasWords));
    }

    auto input = bufferOf(spreadValues(shape.columns, 8u, 1.f));
    auto bias = bufferOf(spreadValues(shape.rows, 9u, 1.f));
    auto output = device.makeBuffer((std::int64_t) sizeof(float) * shape.rowCount);

    auto options = MatVec::Options {};
    options.weights = weights;
    options.rowsPerSimdGroup = rowsPerSimd;
    options.simdGroups = simdGroups;
    options.bias = true;

    auto kernel = MatVec {options};
    kernel.input = input;
    kernel.bias = bias;
    kernel.output = output;
    kernel.columns = (unsigned) shape.columns;
    kernel.rowStart = (unsigned) (shape.rows - shape.rowCount) / 2u;
    kernel.prepare();

    if (!kernel.isValid())
    {
        check(false, "bench: the MatVec pipeline built");
        return;
    }

    auto timed = [&](int copyCount)
    {
        return microsecondsPerDispatch(
            [&](eacp::GPU::ComputePass& pass, int i)
            {
                auto copy = i % copyCount;
                kernel.weights = weightBuffers[(std::size_t) copy];
                kernel.scales = scaleBuffers[(std::size_t) copy];
                kernel.biases = biasBuffers[(std::size_t) copy];
                kernel.dispatch(pass, shape.rowCount);
            });
    };

    auto hot = timed(1);
    auto cold = timed(copies);

    // Bytes a dispatch must read: the rows of W it computes, their scales and
    // biases, x and the bias; plus the output it writes.
    auto streamed = (double) shape.rowCount * shape.columns * (affine ? 1.0 : 2.0)
                    + (affine ? (double) shape.rowCount * shape.columns / 64.0 * 4.0 : 0.0)
                    + 4.0 * (shape.columns + 2.0 * shape.rowCount);

    std::printf("  matvec %-22s %-7s r/sg %d sg %d : hot %7.2f us (%6.1f GB/s)  "
                "cold %7.2f us (%6.1f GB/s)  [%.2f MB]\n",
                shape.name,
                affine ? "affine8" : "bf16",
                rowsPerSimd,
                simdGroups,
                hot,
                streamed / hot / 1e3,
                cold,
                streamed / cold / 1e3,
                streamed / 1e6);
}

void benchAttention(const char* name, int heads, int keyCount, bool sink)
{
    constexpr auto headDim = 128;
    auto width = heads * headDim;

    auto query = bufferOf(spreadValues(width, 1u, 1.f));
    auto keys = bufferOf(spreadValues(keyCount * width, 2u, 1.f));
    auto values = bufferOf(spreadValues(keyCount * width, 3u, 1.f));
    auto valid = bufferOf(filledWith(keyCount, 1.f));
    auto sinkKeys = bufferOf(spreadValues(width, 4u, 1.f));
    auto sinkValues = bufferOf(spreadValues(width, 5u, 1.f));
    auto queryScale = bufferOf(filledWith(headDim, 0.1f));
    auto output = eacp::GPU::Device::shared().makeBuffer((std::int64_t) sizeof(float) * width);

    for (const auto [simdGroups, keysPerStep]: {std::pair {2, 4},
                                                std::pair {4, 4},
                                                std::pair {8, 1},
                                                std::pair {8, 2},
                                                std::pair {16, 1},
                                                std::pair {16, 2}})
    {
        auto options = SingleQueryAttention::Options {};
        options.sink = sink;
        options.queryScale = SingleQueryAttention::QueryScale::PerDim;
        options.simdGroups = simdGroups;
        options.keysPerStep = keysPerStep;

        auto kernel = SingleQueryAttention {options};
        kernel.query = query;
        kernel.keys = keys;
        kernel.values = values;
        kernel.keyValid = valid;
        kernel.sinkKeys = sinkKeys;
        kernel.sinkValues = sinkValues;
        kernel.queryScale = queryScale;
        kernel.output = output;
        kernel.headDim = (unsigned) headDim;
        kernel.keyCount = (unsigned) keyCount;
        kernel.keyStride = (unsigned) width;
        kernel.valueStride = (unsigned) width;
        kernel.prepare();

        auto us = microsecondsPerDispatch([&](eacp::GPU::ComputePass& pass, int)
                                          { kernel.dispatchHeads(pass, heads); });

        std::printf("  attention %-22s simd groups %d keys/step %d : %6.2f us\n",
                    name,
                    simdGroups,
                    keysPerStep,
                    us);
    }
}

void benchSmallKernels()
{
    auto& device = eacp::GPU::Device::shared();

    {
        // The floor: what one serial dispatch costs with nothing in it.
        auto values = bufferOf(filledWith(64, 1.f));
        auto scale = Pointwise {Pointwise::Op::Scale};
        scale.values = values;
        scale.prepare();

        auto us = microsecondsPerDispatch([&](eacp::GPU::ComputePass& pass, int)
                                          { scale.dispatch(pass, 1); });
        std::printf("  empty dispatch (floor)                 : %6.2f us\n", us);
    }

    {
        auto logits = bufferOf(spreadValues(1024, 1u, 10.f));
        auto noise = bufferOf(spreadValues(1024, 2u, 1.f));
        auto tokens = device.makeBuffer(16);

        struct Variant
        {
            int lanes;
            unsigned topK;
            int radixBits;
        };

        for (const auto [lanes, topK, radixBits]: {Variant {32, 40u, 1},
                                                   Variant {64, 40u, 1},
                                                   Variant {64, 40u, 2},
                                                   Variant {128, 40u, 1},
                                                   Variant {256, 40u, 1},
                                                   Variant {512, 40u, 1},
                                                   Variant {128, 0u, 1}})
        {
            auto options = Sampler::Options {};
            options.lanes = lanes;
            options.radixBits = radixBits;
            auto sampler = Sampler {options};
            sampler.logits = logits;
            sampler.noise = noise;
            sampler.tokens = tokens;
            sampler.logitCount = 1024u;
            sampler.topK = topK;
            sampler.prepare();

            auto us = microsecondsPerDispatch([&](eacp::GPU::ComputePass& pass, int)
                                              { sampler.dispatchRows(pass, 1); });
            std::printf("  sampler top-%-2u of 1024 lanes %4d radix bits %d : %6.2f us\n",
                        topK,
                        lanes,
                        radixBits,
                        us);
        }
    }

    {
        auto sublayer = bufferOf(spreadValues(1024, 3u, 1.f));
        auto weight = bufferOf(spreadValues(1024, 4u, 1.f));
        auto residual = bufferOf(spreadValues(1024, 5u, 1.f));
        auto normalised = device.makeBuffer(4 * 1024);

        auto norm = ResidualRMSNorm {true, 256};
        norm.sublayer = sublayer;
        norm.weight = weight;
        norm.nextWeight = weight;
        norm.residual = residual;
        norm.normalised = normalised;
        norm.rowLength = 1024u;
        norm.prepare();

        auto us = microsecondsPerDispatch([&](eacp::GPU::ComputePass& pass, int)
                                          { norm.dispatchRows(pass, 1); });
        std::printf("  residual rmsnorm + next norm, 1024     : %6.2f us\n", us);
    }

    {
        const auto idValues = uintsFilledWith(16, 3u);
        auto ids = device.makeBuffer(idValues.data(),
                                     (std::int64_t) sizeof(std::uint32_t) * 16,
                                     eacp::GPU::BufferUsage::Storage);

        auto matrix = quantizeAffine8(spreadValues(12 * 1024 * 1024, 6u, 1.f), 12 * 1024, 1024);
        auto table = bufferOf(asFloatWords(matrix.words));
        auto scales = bufferOf(asFloatWords(matrix.scales));
        auto biases = bufferOf(asFloatWords(matrix.biases));
        auto output = device.makeBuffer(4 * 1024);

        auto gather = EmbeddingSum {EmbeddingSum::Weights::Affine8};
        gather.ids = ids;
        gather.table = table;
        gather.scales = scales;
        gather.biases = biases;
        gather.output = output;
        gather.idStride = 1024u;
        gather.prepare();

        auto us = microsecondsPerDispatch([&](eacp::GPU::ComputePass& pass, int)
                                          { gather.dispatch(pass, 1024, 12); });
        std::printf("  embedding mean of 12 x 1024 (affine8)   : %6.2f us\n", us);
    }
}
} // namespace

auto tBenchMatVec = test("EDSL/LM/Bench/matVec") = []
{
    if (!benchEnabled())
        return;

    const MatVecShape shapes[] = {
        {"1024->4096 (ffn up)", 1024, 4096, 4096},
        {"4096->1024 (ffn down)", 4096, 1024, 1024},
        {"1024->3072 (qkv)", 1024, 3072, 3072},
        {"768->12294[1024]", 768, 12294, 1024},
        {"768->3072 (depth ffn)", 768, 3072, 3072},
    };

    for (const auto& shape: shapes)
    {
        for (const auto rowsPerSimd: {1, 2, 4, 8})
            for (const auto simdGroups: {2, 4})
                benchMatVec(shape, MatVec::Weights::Affine8, rowsPerSimd, simdGroups);

        benchMatVec(shape, MatVec::Weights::BFloat16, 4, 2);
    }
};

auto tBenchOthers = test("EDSL/LM/Bench/others") = []
{
    if (!benchEnabled())
        return;

    benchAttention("temporal 8h x 42+sink", 8, 42, true);
    benchAttention("depth 6h x 12", 6, 12, false);
    benchSmallKernels();
};
