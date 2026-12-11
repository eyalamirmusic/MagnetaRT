#include "Depthformer.h"

#include "Attention.h"
#include "Embedding.h"
#include "MatVec.h"
#include "Norms.h"
#include "Pointwise.h"
#include "QuantizedWeights.h"
#include "Sampler.h"

#if defined(__APPLE__)
#include <eacp/Core/ObjC/AutoReleasePool.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <string>

namespace MRT::EDSL
{
namespace
{
using eacp::GPU::Buffer;
using eacp::GPU::BufferRange;
using Clock = std::chrono::steady_clock;

constexpr std::int64_t floatBytes = 4;

// mrt2_small's shapes.
constexpr auto encoderDim = 256;
constexpr auto mulanDim = 768;
constexpr auto mulanLevels = 12;
constexpr auto mulanVocabPerLevel = 1031;
constexpr auto regularChannels = 132;
constexpr auto temporalDim = 1024;
constexpr auto temporalLayers = 12;
constexpr auto temporalHeads = 8;
constexpr auto temporalFfn = 4096;
constexpr auto depthDim = 768;
constexpr auto depthLayers = 2;
constexpr auto depthHeads = 6;
constexpr auto depthFfn = 3072;
constexpr auto headDim = 128;
// 41 past frames and the current one; the sink comes on top.
constexpr auto ringSlots = 42;
constexpr auto levels = Depthformer::levelCount;
constexpr auto window = Depthformer::codebookSize;

double millisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

BufferRange all(const Buffer& buffer)
{
    return BufferRange::of(buffer);
}

// floats [first, first + count) of a buffer; offsets here are multiples of
// 256 floats, inside every backend's bind alignment.
BufferRange slice(const Buffer& buffer, int first, int count)
{
    return {&buffer, (std::int64_t) first * floatBytes, (std::int64_t) count * floatBytes};
}

Vector<float> readFloats(const Buffer& buffer, int count)
{
    auto values = Vector<float>();
    values.resize(count);
    buffer.read(values.data(), (std::int64_t) count * floatBytes);
    return values;
}

struct Matrix
{
    BufferRange weight, scales, biases;
    int rows = 0;
    int columns = 0;
};

struct AttentionWeights
{
    Matrix q, k, v, out;
    std::unique_ptr<Buffer> preNorm, postNorm, queryScale, sinkKeys, sinkValues;
};

struct FfnWeights
{
    Matrix fc1, fc2;
    std::unique_ptr<Buffer> fc1Bias, fc2Bias, preNorm, postNorm;
};

struct TemporalLayer
{
    AttentionWeights self, cross;
    FfnWeights ffn;
    std::unique_ptr<Buffer> selfKeys, selfValues, crossKeys, crossValues;
};

struct DepthLayer
{
    AttentionWeights self;
    FfnWeights ffn;
    std::unique_ptr<Buffer> keys, values;
};
} // namespace

struct Depthformer::State
{
    State(const SafeTensorsFile& weightsToUse, eacp::GPU::Device& deviceToUse)
        : weights(weightsToUse)
        , device(deviceToUse)
    {
    }

    const SafeTensorsFile& weights;

    // Every buffer, pipeline and command buffer is this Device's.
    eacp::GPU::Device& device;

    std::unique_ptr<Buffer> storageBuffer(const void* data, std::int64_t bytes)
    {
        return std::make_unique<Buffer>(device.makeBuffer(
            data, std::max<std::int64_t>(bytes, 16), eacp::GPU::BufferUsage::Storage));
    }

    std::unique_ptr<Buffer> floatBuffer(const Vector<float>& values)
    {
        return storageBuffer(values.data(), (std::int64_t) values.size() * floatBytes);
    }

    std::unique_ptr<Buffer> zeroFloats(int count)
    {
        auto zeros = Vector<float>();
        zeros.resize(count, 0.f);
        return floatBuffer(zeros);
    }

    std::unique_ptr<Buffer> zeroUInts(int count)
    {
        auto zeros = Vector<std::uint32_t>();
        zeros.resize(count, 0u);
        return storageBuffer(zeros.data(), (std::int64_t) zeros.size() * 4);
    }

    // Kernels, each dispatched many times a frame with its own bindings.
    MatVec project {{.roundToBFloat16 = true, .mlxOrder = true}};
    MatVec projectBiased {{.bias = true, .roundToBFloat16 = true, .mlxOrder = true}};
    MatVec projectGelu {{.activation = MatVec::Activation::GeluTanh,
                         .bias = true,
                         .roundToBFloat16 = true,
                         .mlxOrder = true}};
    MatVec projectLogits {{.activation = MatVec::Activation::Softcap,
                           .bias = true,
                           .roundToBFloat16 = true,
                           .mlxOrder = true}};
    WindowAttention temporalAttention {{.sink = true, .maxPositions = 1 + ringSlots}};
    WindowAttention depthAttention {{.sink = false, .maxPositions = levels + 1}};
    ResidualRMSNorm residualNorm {{.roundToBFloat16 = true, .mlxOrder = true}};
    ResidualRMSNorm residualOnly {{.nextNorm = false, .roundToBFloat16 = true, .mlxOrder = true}};
    ResidualRMSNorm normOnly {{.roundToBFloat16 = true, .addSublayer = false, .mlxOrder = true}};
    LayerNorm layerNorm {256, true, true};
    EmbeddingSum mulanSum {{.weights = EmbeddingSum::Weights::Affine8,
                            .summation = EmbeddingSum::Summation::BFloat16Strided8}};
    EmbeddingSum regularMean {{.weights = EmbeddingSum::Weights::BFloat16, .roundOutput = true}};
    EmbeddingSum tokenEmbedding {{.weights = EmbeddingSum::Weights::Affine8, .roundOutput = true}};
    Pointwise branchMean {Pointwise::Op::AverageBFloat16};
    Pointwise copy {Pointwise::Op::Copy};
    Sampler greedy {{.mode = Sampler::Mode::Greedy}};
    Sampler gumbel {{.mode = Sampler::Mode::Gumbel}};

    // Weights.
    Matrix mulanEmbedding, mulanProjection, tokenTable, depthIn, toLogits;
    BufferRange regularTable;
    std::unique_ptr<Buffer> encoderNormScale, encoderNormBias, finalNormScale, finalNormBias,
        logitBias;
    TemporalLayer temporal[temporalLayers];
    DepthLayer depth[depthLayers];
    std::map<std::string, std::unique_ptr<Buffer>> alignedCopies;

    // Activations and state.
    std::unique_ptr<Buffer> encoderRows, forced, tokens, noise, dummy,
        dummyUInts;
    std::unique_ptr<Buffer> mulan, encoderA, encoderB, encoderOut;
    std::unique_ptr<Buffer> x, normalised, query, context, sublayer, hidden;
    std::unique_ptr<Buffer> dx, dNormalised, dQuery, dContext, dSublayer, dHidden;
    std::unique_ptr<Buffer> depthInput, depthHidden, logits;
    std::unique_ptr<Buffer> tapTemporalInput, tapLayers, tapSelf, tapCross, tapFfn;

    std::unique_ptr<Buffer> probes[probeCount];
    int probeLayer = -1;

    void probe(ComputePass& pass, int layer, int index, const BufferRange& from, int count)
    {
        if (layer == probeLayer)
            dispatchCopy(pass, slice(*probes[index], 0, count), from, count);
    }

    int steps = 0;
    bool capture = false;
    bool timedPasses = false;
    int dispatches = 0;
    std::mt19937_64 random;
    Vector<float> noiseValues;
    Stats stats;

    // ---- loading ----

    // A range of the file for a tensor read in 16-byte records: bound where
    // it lies when its offset allows (always, for the 256-byte aligned files
    // export_weights.py writes), else copied once (the loader's own fallback
    // only guarantees the device's bind alignment).
    BufferRange recordRange(const std::string& name)
    {
        const auto& info = weights.tensor(name);

        if (info.fileOffset % 16 == 0)
            return weights.range(name, device);

        auto bytes = weights.bytes(info);
        auto& copy = alignedCopies[name];
        copy = storageBuffer(bytes.data(), (std::int64_t) bytes.size());
        return {copy.get(), 0, info.byteCount};
    }

    Vector<float> floatsOf(const std::string& name) const
    {
        const auto& info = weights.tensor(name);
        auto bytes = weights.bytes(info);
        auto values = Vector<float>();

        if (info.dtype == TensorDType::BF16)
        {
            values.resize((int) (bytes.size() / 2));

            for (auto i = 0; i < values.size(); ++i)
            {
                auto bits = std::uint16_t {};
                std::memcpy(&bits, bytes.data() + 2 * i, 2);
                values[i] = fromBFloat16(bits);
            }
        }
        else if (info.dtype == TensorDType::F32)
        {
            values.resize((int) (bytes.size() / 4));
            std::memcpy(values.data(), bytes.data(), bytes.size());
        }
        else
        {
            throw SafeTensorsError("Depthformer: tensor '" + name + "' is " + info.dtypeName
                                   + ", expected bf16 or f32");
        }

        return values;
    }

    std::unique_ptr<Buffer> floatTensor(const std::string& name, std::int64_t count)
    {
        weights.requireShape(name, {count});
        return floatBuffer(floatsOf(name));
    }

    Matrix matrix(const std::string& name, int rows, int columns)
    {
        weights.requireShape(name + ".weight", {rows, columns});
        weights.requireShape(name + ".scales", {rows, columns / 64});
        weights.requireShape(name + ".biases", {rows, columns / 64});

        if (weights.tensor(name + ".weight").dtype != TensorDType::U8)
            throw SafeTensorsError("Depthformer: '" + name
                                   + ".weight' is not uint8: needs the q8 weights file");

        return {recordRange(name + ".weight"),
                weights.range(name + ".scales", device),
                weights.range(name + ".biases", device),
                rows,
                columns};
    }

    void loadAttention(AttentionWeights& a,
                       const std::string& prefix,
                       int dim,
                       int heads,
                       int keyColumns,
                       bool sink)
    {
        a.q = matrix(prefix + ".q", heads * headDim, dim);
        a.k = matrix(prefix + ".k", heads * headDim, keyColumns);
        a.v = matrix(prefix + ".v", heads * headDim, keyColumns);
        a.out = matrix(prefix + ".out", dim, heads * headDim);
        a.preNorm = floatTensor(prefix + ".pre_norm.scale", dim);
        a.postNorm = floatTensor(prefix + ".post_norm.scale", dim);

        weights.requireShape(prefix + ".q_scale_vec", {headDim});
        auto scaleVector = floatsOf(prefix + ".q_scale_vec");
        a.queryScale = floatBuffer(scaleVector);

        if (sink)
        {
            weights.requireShape(prefix + ".sink_key", {heads, headDim});
            weights.requireShape(prefix + ".sink_value", {heads, headDim});
            a.sinkKeys = floatBuffer(sinkKeysForScaledQuery(floatsOf(prefix + ".sink_key"), scaleVector));
            a.sinkValues = floatBuffer(floatsOf(prefix + ".sink_value"));
        }
    }

    void loadFfn(FfnWeights& f, const std::string& prefix, int dim, int hiddenDim)
    {
        f.fc1 = matrix(prefix + ".fc1", hiddenDim, dim);
        f.fc2 = matrix(prefix + ".fc2", dim, hiddenDim);
        f.fc1Bias = floatTensor(prefix + ".fc1.bias", hiddenDim);
        f.fc2Bias = floatTensor(prefix + ".fc2.bias", dim);
        f.preNorm = floatTensor(prefix + ".pre_norm.scale", dim);
        f.postNorm = floatTensor(prefix + ".post_norm.scale", dim);
    }

    void loadWeights()
    {
        mulanEmbedding =
            matrix("encoder.mulan_embedding", mulanLevels * mulanVocabPerLevel, mulanDim);
        mulanProjection = matrix("encoder.mulan_proj", encoderDim, mulanDim);
        weights.requireShape("encoder.regular_embedding.weight", {1536, encoderDim});
        regularTable = recordRange("encoder.regular_embedding.weight");
        encoderNormScale = floatTensor("encoder.ln.scale", encoderDim);
        encoderNormBias = floatTensor("encoder.ln.bias", encoderDim);

        tokenTable = matrix("decoder.embedding", vocabSize, temporalDim);

        for (auto l = 0; l < temporalLayers; ++l)
        {
            auto prefix = "temporal.layers." + std::to_string(l);
            auto& layer = temporal[l];
            loadAttention(layer.self, prefix + ".self_attn", temporalDim, temporalHeads, temporalDim, true);
            loadAttention(layer.cross, prefix + ".cross_attn", temporalDim, temporalHeads, encoderDim, true);
            loadFfn(layer.ffn, prefix + ".ffn", temporalDim, temporalFfn);
        }

        depthIn = matrix("depth.in_proj", depthDim, temporalDim);

        for (auto l = 0; l < depthLayers; ++l)
        {
            auto prefix = "depth.layers." + std::to_string(l);
            loadAttention(depth[l].self, prefix + ".self_attn", depthDim, depthHeads, depthDim, false);
            loadFfn(depth[l].ffn, prefix + ".ffn", depthDim, depthFfn);
        }

        finalNormScale = floatTensor("depth.final_ln.scale", depthDim);
        finalNormBias = floatTensor("depth.final_ln.bias", depthDim);
        toLogits = matrix("depth.to_logits", vocabSize, depthDim);
        logitBias = floatTensor("depth.to_logits.bias", vocabSize);
    }

    void makeBuffers()
    {
        encoderRows = zeroUInts(encoderChannels);
        forced = zeroUInts(levels);
        tokens = zeroUInts(levels);
        noiseValues.resize(levels * window, 0.f);
        noise = floatBuffer(noiseValues);
        dummy = zeroFloats(1024);
        dummyUInts = zeroUInts(16);

        mulan = zeroFloats(mulanDim);
        encoderA = zeroFloats(encoderDim);
        encoderB = zeroFloats(encoderDim);
        encoderOut = zeroFloats(encoderDim);

        x = zeroFloats(temporalDim);
        normalised = zeroFloats(temporalDim);
        query = zeroFloats(temporalDim);
        context = zeroFloats(temporalDim);
        sublayer = zeroFloats(temporalDim);
        hidden = zeroFloats(temporalFfn);

        dx = zeroFloats(depthDim);
        dNormalised = zeroFloats(depthDim);
        dQuery = zeroFloats(depthDim);
        dContext = zeroFloats(depthDim);
        dSublayer = zeroFloats(depthDim);
        dHidden = zeroFloats(depthFfn);

        depthInput = zeroFloats(levels * temporalDim);
        depthHidden = zeroFloats(levels * depthDim);
        logits = zeroFloats(levels * window);

        tapTemporalInput = zeroFloats(temporalDim);
        tapLayers = zeroFloats(temporalLayers * temporalDim);
        tapSelf = zeroFloats(temporalDim);
        tapCross = zeroFloats(temporalDim);
        tapFfn = zeroFloats(temporalDim);

        for (auto& p: probes)
            p = zeroFloats(temporalFfn);

        for (auto& layer: temporal)
        {
            layer.selfKeys = zeroFloats(ringSlots * temporalDim);
            layer.selfValues = zeroFloats(ringSlots * temporalDim);
            layer.crossKeys = zeroFloats(ringSlots * temporalDim);
            layer.crossValues = zeroFloats(ringSlots * temporalDim);
        }

        for (auto& layer: depth)
        {
            layer.keys = zeroFloats(levels * depthDim);
            layer.values = zeroFloats(levels * depthDim);
        }
    }

    void prepareKernels()
    {
        for (auto* kernel: {&project, &projectBiased, &projectGelu, &projectLogits})
            kernel->prepare(device);

        temporalAttention.prepare(device);
        depthAttention.prepare(device);
        residualNorm.prepare(device);
        residualOnly.prepare(device);
        normOnly.prepare(device);
        layerNorm.prepare(device);
        mulanSum.prepare(device);
        regularMean.prepare(device);
        tokenEmbedding.prepare(device);
        branchMean.prepare(device);
        copy.prepare(device);
        greedy.prepare(device);
        gumbel.prepare(device);
    }

    void reset(std::uint64_t seed)
    {
        auto zeroTokens = Vector<std::uint32_t>();
        zeroTokens.resize(levels, 0u); // SOS: id 0 for every level
        tokens->update(zeroTokens.data(), levels * 4);

        // The rings' contents need no clearing: attention reads only the
        // slots of frames since the step count went back to 0.
        steps = 0;
        random.seed(seed);
    }

    // ---- recording ----

    void dispatchProjection(ComputePass& pass,
                            MatVec& kernel,
                            const Matrix& m,
                            const BufferRange& input,
                            const BufferRange& output,
                            unsigned outputOffset = 0,
                            const Buffer* bias = nullptr,
                            int rowStart = 0,
                            int rowCount = -1)
    {
        kernel.input = input;
        kernel.weights = m.weight;
        kernel.scales = m.scales;
        kernel.biases = m.biases;
        kernel.bias = all(bias != nullptr ? *bias : *dummy);
        kernel.output = output;
        kernel.columns = (unsigned) m.columns;
        kernel.rowStart = (unsigned) rowStart;
        kernel.outputOffset = outputOffset;
        kernel.outputStride = 0u;
        kernel.dispatch(pass, rowCount < 0 ? m.rows : rowCount, 1);
        ++dispatches;
    }

    void dispatchNorm(ComputePass& pass,
                      ResidualRMSNorm& kernel,
                      const Buffer& sublayerBuffer,
                      const Buffer& weight,
                      const Buffer* nextWeight,
                      const Buffer& residual,
                      const Buffer& normalisedBuffer,
                      int width)
    {
        kernel.sublayer = all(sublayerBuffer);
        kernel.weight = all(weight);
        kernel.nextWeight = all(nextWeight != nullptr ? *nextWeight : *dummy);
        kernel.residual = all(residual);
        kernel.normalised = all(normalisedBuffer);
        kernel.rowLength = (unsigned) width;
        kernel.dispatchRows(pass, 1);
        ++dispatches;
    }

    void dispatchAttention(ComputePass& pass,
                           WindowAttention& kernel,
                           const AttentionWeights& a,
                           const Buffer& queryBuffer,
                           const Buffer& keys,
                           const Buffer& values,
                           const Buffer& output,
                           int width,
                           int heads,
                           int window,
                           int ringSize,
                           int newestSlot,
                           int available)
    {
        kernel.query = all(queryBuffer);
        kernel.keys = all(keys);
        kernel.values = all(values);
        kernel.sinkKeys = all(a.sinkKeys ? *a.sinkKeys : *dummy);
        kernel.sinkValues = all(a.sinkValues ? *a.sinkValues : *dummy);
        kernel.queryScale = all(*a.queryScale);
        kernel.output = all(output);
        kernel.width = (unsigned) width;
        kernel.window = (unsigned) window;
        kernel.ringSize = (unsigned) ringSize;
        kernel.newestSlot = (unsigned) newestSlot;
        kernel.available = (unsigned) available;
        kernel.dispatchHeads(pass, heads);
        ++dispatches;
    }

    void dispatchCopy(ComputePass& pass, const BufferRange& to, const BufferRange& from, int count)
    {
        copy.values = to;
        copy.addend = from;
        copy.dispatch(pass, count);
        ++dispatches;
    }

    void dispatchEmbedding(ComputePass& pass,
                           EmbeddingSum& kernel,
                           const Buffer& ids,
                           int idsOffset,
                           int tokenCount,
                           const BufferRange& table,
                           const BufferRange& scales,
                           const BufferRange& biases,
                           const BufferRange& output,
                           int dimension,
                           float factor)
    {
        kernel.ids = all(ids);
        kernel.idsOffset = (unsigned) idsOffset;
        kernel.table = table;
        kernel.scales = scales;
        kernel.biases = biases;
        kernel.output = output;
        kernel.idBase = 0u;
        kernel.idStride = 0u;
        kernel.accumulate = 0u;
        kernel.factor = factor;
        kernel.dispatch(pass, dimension, tokenCount);
        ++dispatches;
    }

    void recordEncoder(ComputePass& pass)
    {
        dispatchEmbedding(pass,
                          mulanSum,
                          *encoderRows,
                          0,
                          mulanLevels,
                          mulanEmbedding.weight,
                          mulanEmbedding.scales,
                          mulanEmbedding.biases,
                          all(*mulan),
                          mulanDim,
                          1.f);
        dispatchProjection(pass, project, mulanProjection, all(*mulan), all(*encoderA));
        dispatchEmbedding(pass,
                          regularMean,
                          *encoderRows,
                          mulanLevels,
                          regularChannels,
                          regularTable,
                          all(*dummy),
                          all(*dummy),
                          all(*encoderB),
                          encoderDim,
                          1.f / (float) regularChannels);

        branchMean.values = all(*encoderA);
        branchMean.addend = all(*encoderB);
        branchMean.dispatch(pass, encoderDim);
        ++dispatches;

        layerNorm.input = all(*encoderA);
        layerNorm.scale = all(*encoderNormScale);
        layerNorm.bias = all(*encoderNormBias);
        layerNorm.output = all(*encoderOut);
        layerNorm.rowLength = (unsigned) encoderDim;
        layerNorm.dispatchRows(pass, 1);
        ++dispatches;
    }

    void recordTemporal(ComputePass& pass)
    {
        const auto slot = (unsigned) (steps % ringSlots);
        const auto ringOffset = slot * (unsigned) temporalDim;
        // Frames in the window, this one included.
        const auto available = std::min(steps + 1, ringSlots);

        // The mean of the previous frame's 12 embeddings, times 32.
        dispatchEmbedding(pass,
                          tokenEmbedding,
                          *tokens,
                          0,
                          levels,
                          tokenTable.weight,
                          tokenTable.scales,
                          tokenTable.biases,
                          all(*x),
                          temporalDim,
                          32.f * (1.f / (float) levels));

        if (capture)
            dispatchCopy(pass, all(*tapTemporalInput), all(*x), temporalDim);

        dispatchNorm(pass, normOnly, *dummy, *dummy, temporal[0].self.preNorm.get(), *x, *normalised, temporalDim);

        for (auto l = 0; l < temporalLayers; ++l)
        {
            auto& layer = temporal[l];
            auto last = l == temporalLayers - 1;

            // Self-attention over this layer's ring.
            dispatchProjection(pass, project, layer.self.q, all(*normalised), all(*query));
            dispatchProjection(pass, project, layer.self.k, all(*normalised), all(*layer.selfKeys), ringOffset);
            dispatchProjection(pass, project, layer.self.v, all(*normalised), all(*layer.selfValues), ringOffset);
            dispatchAttention(pass,
                              temporalAttention,
                              layer.self,
                              *query,
                              *layer.selfKeys,
                              *layer.selfValues,
                              *context,
                              temporalDim,
                              temporalHeads,
                              ringSlots,
                              ringSlots,
                              (int) slot,
                              available);
            dispatchProjection(pass, project, layer.self.out, all(*context), all(*sublayer));
            probe(pass, l, 0, all(*normalised), temporalDim);
            probe(pass, l, 1, all(*query), temporalDim);
            probe(pass, l, 2, slice(*layer.selfKeys, (int) ringOffset, temporalDim), temporalDim);
            probe(pass, l, 3, slice(*layer.selfValues, (int) ringOffset, temporalDim), temporalDim);
            probe(pass, l, 4, all(*context), temporalDim);
            probe(pass, l, 5, all(*sublayer), temporalDim);
            dispatchNorm(pass, residualNorm, *sublayer, *layer.self.postNorm, layer.cross.preNorm.get(), *x, *normalised, temporalDim);
            probe(pass, l, 6, all(*x), temporalDim);
            probe(pass, l, 7, all(*normalised), temporalDim);

            if (capture && l == 0)
                dispatchCopy(pass, all(*tapSelf), all(*x), temporalDim);

            // Cross-attention: this frame's encoder output joins the ring.
            dispatchProjection(pass, project, layer.cross.q, all(*normalised), all(*query));
            dispatchProjection(pass, project, layer.cross.k, all(*encoderOut), all(*layer.crossKeys), ringOffset);
            dispatchProjection(pass, project, layer.cross.v, all(*encoderOut), all(*layer.crossValues), ringOffset);
            dispatchAttention(pass,
                              temporalAttention,
                              layer.cross,
                              *query,
                              *layer.crossKeys,
                              *layer.crossValues,
                              *context,
                              temporalDim,
                              temporalHeads,
                              ringSlots,
                              ringSlots,
                              (int) slot,
                              available);
            dispatchProjection(pass, project, layer.cross.out, all(*context), all(*sublayer));
            probe(pass, l, 8, all(*query), temporalDim);
            probe(pass, l, 9, all(*context), temporalDim);
            probe(pass, l, 10, all(*sublayer), temporalDim);
            dispatchNorm(pass, residualNorm, *sublayer, *layer.cross.postNorm, layer.ffn.preNorm.get(), *x, *normalised, temporalDim);
            probe(pass, l, 11, all(*x), temporalDim);
            probe(pass, l, 12, all(*normalised), temporalDim);

            if (capture && l == 0)
                dispatchCopy(pass, all(*tapCross), all(*x), temporalDim);

            // Feed-forward.
            dispatchProjection(pass, projectGelu, layer.ffn.fc1, all(*normalised), all(*hidden), 0, layer.ffn.fc1Bias.get());
            dispatchProjection(pass, projectBiased, layer.ffn.fc2, all(*hidden), all(*sublayer), 0, layer.ffn.fc2Bias.get());
            probe(pass, l, 13, all(*hidden), temporalFfn);
            probe(pass, l, 14, all(*sublayer), temporalDim);

            if (last)
                dispatchNorm(pass, residualOnly, *sublayer, *layer.ffn.postNorm, nullptr, *x, *normalised, temporalDim);
            else
                dispatchNorm(pass, residualNorm, *sublayer, *layer.ffn.postNorm, temporal[l + 1].self.preNorm.get(), *x, *normalised, temporalDim);

            probe(pass, l, 15, all(*x), temporalDim);

            if (capture && l == 0)
                dispatchCopy(pass, all(*tapFfn), all(*x), temporalDim);

            if (capture)
                dispatchCopy(pass, slice(*tapLayers, l * temporalDim, temporalDim), all(*x), temporalDim);
        }

        // The temporal output is level 0's depth input.
        dispatchCopy(pass, slice(*depthInput, 0, temporalDim), all(*x), temporalDim);
    }

    void recordDepth(ComputePass& pass, const Sampling& sampling, bool forcing)
    {
        const auto isGreedy = sampling.temperature <= 0.f;
        auto& sampler = isGreedy ? greedy : gumbel;

        for (auto level = 0; level < levels; ++level)
        {
            auto input = slice(*depthInput, level * temporalDim, temporalDim);
            auto hiddenOut = slice(*depthHidden, level * depthDim, depthDim);
            const auto levelOffset = (unsigned) (level * depthDim);

            if (level > 0)
                dispatchEmbedding(pass,
                                  tokenEmbedding,
                                  *tokens,
                                  level - 1,
                                  1,
                                  tokenTable.weight,
                                  tokenTable.scales,
                                  tokenTable.biases,
                                  input,
                                  temporalDim,
                                  32.f);

            dispatchProjection(pass, project, depthIn, input, all(*dx));
            dispatchNorm(pass, normOnly, *dummy, *dummy, depth[0].self.preNorm.get(), *dx, *dNormalised, depthDim);

            for (auto l = 0; l < depthLayers; ++l)
            {
                auto& layer = depth[l];
                auto last = l == depthLayers - 1;

                dispatchProjection(pass, project, layer.self.q, all(*dNormalised), all(*dQuery));
                dispatchProjection(pass, project, layer.self.k, all(*dNormalised), all(*layer.keys), levelOffset);
                dispatchProjection(pass, project, layer.self.v, all(*dNormalised), all(*layer.values), levelOffset);
                dispatchAttention(pass,
                                  depthAttention,
                                  layer.self,
                                  *dQuery,
                                  *layer.keys,
                                  *layer.values,
                                  *dContext,
                                  depthDim,
                                  depthHeads,
                                  levels + 1,
                                  levels,
                                  level,
                                  level + 1);
                dispatchProjection(pass, project, layer.self.out, all(*dContext), all(*dSublayer));
                dispatchNorm(pass, residualNorm, *dSublayer, *layer.self.postNorm, layer.ffn.preNorm.get(), *dx, *dNormalised, depthDim);

                dispatchProjection(pass, projectGelu, layer.ffn.fc1, all(*dNormalised), all(*dHidden), 0, layer.ffn.fc1Bias.get());
                dispatchProjection(pass, projectBiased, layer.ffn.fc2, all(*dHidden), all(*dSublayer), 0, layer.ffn.fc2Bias.get());

                if (last)
                    dispatchNorm(pass, residualOnly, *dSublayer, *layer.ffn.postNorm, nullptr, *dx, *dNormalised, depthDim);
                else
                    dispatchNorm(pass, residualNorm, *dSublayer, *layer.ffn.postNorm, depth[l + 1].self.preNorm.get(), *dx, *dNormalised, depthDim);
            }

            layerNorm.input = all(*dx);
            layerNorm.scale = all(*finalNormScale);
            layerNorm.bias = all(*finalNormBias);
            layerNorm.output = hiddenOut;
            layerNorm.rowLength = (unsigned) depthDim;
            layerNorm.dispatchRows(pass, 1);
            ++dispatches;

            // Only this level's 1024-wide window of the 12294 logits.
            const auto windowStart = reservedTokens + level * window;
            projectLogits.cap = 30.f;
            dispatchProjection(pass,
                               projectLogits,
                               toLogits,
                               hiddenOut,
                               all(*logits),
                               (unsigned) (level * window),
                               logitBias.get(),
                               windowStart,
                               window);

            sampler.logits = slice(*logits, level * window, window);
            sampler.noise = slice(*noise, level * window, window);
            sampler.tokens = all(*tokens);
            sampler.forced = all(forcing ? *forced : *dummyUInts);
            sampler.forcing = forcing ? 1u : 0u;
            sampler.logitCount = (unsigned) window;
            sampler.topK = sampling.topK > 0 && sampling.topK < window ? (unsigned) sampling.topK : 0u;
            sampler.idOffset = (unsigned) windowStart;
            sampler.temperature = isGreedy ? 0.f : sampling.temperature;
            sampler.tokenIndex = (unsigned) level;
            sampler.dispatchRows(pass, 1);
            ++dispatches;
        }
    }

    void uploadInputs(const Conditioning& conditioning,
                      const Sampling& sampling,
                      std::span<const std::int32_t> forcedIds,
                      bool& forcing)
    {
        uploadEncoderRows(conditioning);

        forcing = false;

        if (!forcedIds.empty())
        {
            std::uint32_t values[levels];

            for (auto l = 0; l < levels; ++l)
            {
                auto id = l < (int) forcedIds.size() ? forcedIds[(std::size_t) l] : noForcedToken;
                values[l] = id == noForcedToken ? Sampler::noForcedToken : (std::uint32_t) id;
                forcing = forcing || id != noForcedToken;
            }

            if (forcing)
                forced->update(values, sizeof(values));
        }

        if (sampling.temperature > 0.f)
        {
            // Gumbel(0, 1): -log(-log(u)), u uniform in (0, 1).
            auto uniform = std::uniform_real_distribution<double>(0.0, 1.0);

            for (auto& value: noiseValues)
            {
                auto u = uniform(random);
                u = std::clamp(u, 1e-12, 1.0 - 1e-12);
                value = (float) -std::log(-std::log(u));
            }

            noise->update(noiseValues.data(), (std::int64_t) noiseValues.size() * floatBytes);
        }
    }

    void setPreviousCodes(std::span<const std::int32_t> codes)
    {
        std::uint32_t ids[levels];

        for (auto l = 0; l < levels; ++l)
        {
            auto code = l < (int) codes.size() ? codes[(std::size_t) l] : 0;
            ids[l] = (std::uint32_t) (reservedTokens + l * codebookSize
                                      + std::clamp(code, 0, codebookSize - 1));
        }

        tokens->update(ids, sizeof(ids));
    }

    void advance(const Conditioning& conditioning, std::span<const std::int32_t> codes)
    {
#if defined(__APPLE__)
        auto pool = eacp::ObjC::AutoReleasePool {};
#endif

        uploadEncoderRows(conditioning);
        setPreviousCodes(codes);

        dispatches = 0;
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute("depthformer-advance");
            recordEncoder(pass);
            recordTemporal(pass);
        }

        commands.commit();
        ++steps;
    }

    // ---- state as bytes ----

    static constexpr std::uint32_t stateMagic = 0x4d445346u; // "FSDM"
    static constexpr std::uint32_t stateVersion = 1;
    static constexpr std::int64_t ringFloats = (std::int64_t) ringSlots * temporalDim;

    template <typename T>
    static void put(std::vector<std::uint8_t>& out, const T& value)
    {
        const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
        out.insert(out.end(), bytes, bytes + sizeof(T));
    }

    std::vector<std::uint8_t> saveState() const
    {
        auto out = std::vector<std::uint8_t> {};
        auto rngText = std::ostringstream {};
        rngText << random;
        const auto rng = rngText.str();

        out.reserve(64 + rng.size() + (size_t) (temporalLayers * 4 * ringFloats * floatBytes));
        put(out, stateMagic);
        put(out, stateVersion);
        put(out, (std::int32_t) steps);

        std::uint32_t ids[levels];
        tokens->read(ids, sizeof(ids));

        for (auto id: ids)
            put(out, id);

        put(out, (std::uint32_t) rng.size());
        out.insert(out.end(), rng.begin(), rng.end());

        const auto ringBytes = ringFloats * floatBytes;

        for (const auto& layer: temporal)
        {
            for (const auto* ring: {layer.selfKeys.get(),
                                    layer.selfValues.get(),
                                    layer.crossKeys.get(),
                                    layer.crossValues.get()})
            {
                const auto at = out.size();
                out.resize(at + (size_t) ringBytes);
                ring->read(out.data() + at, ringBytes);
            }
        }

        return out;
    }

    bool loadState(std::span<const std::uint8_t> bytes, std::string& error)
    {
        auto at = std::size_t {0};

        auto take = [&](void* to, std::size_t count)
        {
            if (at + count > bytes.size())
                return false;

            std::memcpy(to, bytes.data() + at, count);
            at += count;
            return true;
        };

        auto magic = std::uint32_t {};
        auto version = std::uint32_t {};
        auto savedSteps = std::int32_t {};
        std::uint32_t ids[levels];
        auto rngSize = std::uint32_t {};

        if (!take(&magic, 4) || !take(&version, 4) || magic != stateMagic
            || version != stateVersion)
        {
            error = "not a Depthformer state";
            return false;
        }

        if (!take(&savedSteps, 4) || !take(ids, sizeof(ids)) || !take(&rngSize, 4)
            || savedSteps < 0 || at + rngSize > bytes.size())
        {
            error = "the Depthformer state is cut short";
            return false;
        }

        auto rngText = std::string(reinterpret_cast<const char*>(bytes.data() + at), rngSize);
        at += rngSize;

        const auto ringBytes = (std::size_t) (ringFloats * floatBytes);

        if (bytes.size() - at != ringBytes * temporalLayers * 4)
        {
            error = "the Depthformer state has the wrong size for mrt2_small";
            return false;
        }

        for (auto id: ids)
        {
            if (id >= (std::uint32_t) vocabSize)
            {
                error = "the Depthformer state holds an invalid token";
                return false;
            }
        }

        auto restored = std::mt19937_64 {};
        auto stream = std::istringstream {rngText};
        stream >> restored;

        if (stream.fail())
        {
            error = "the Depthformer state's random generator does not parse";
            return false;
        }

        for (auto& layer: temporal)
        {
            for (auto* ring: {layer.selfKeys.get(),
                              layer.selfValues.get(),
                              layer.crossKeys.get(),
                              layer.crossValues.get()})
            {
                ring->update(bytes.data() + at, (std::int64_t) ringBytes);
                at += ringBytes;
            }
        }

        tokens->update(ids, sizeof(ids));
        steps = savedSteps;
        random = restored;
        return true;
    }

    void uploadEncoderRows(const Conditioning& conditioning)
    {
        // The encoder's gather rows: MuLan level l's id + l * 1031, then each
        // regular channel's id + its table offset.
        auto ids = encoderIds(conditioning);
        std::uint32_t rows[encoderChannels];
        static constexpr int vocabs[4] = {9, 47, 47, 15};

        for (auto l = 0; l < mulanLevels; ++l)
            rows[l] = (std::uint32_t) (std::clamp(ids[l], 0, mulanVocabPerLevel - 1)
                                       + l * mulanVocabPerLevel);

        auto offset = 0;

        for (auto c = 0; c < regularChannels; ++c)
        {
            auto vocab = c < 128 ? 11 : vocabs[c - 128];
            rows[mulanLevels + c] =
                (std::uint32_t) (std::clamp(ids[mulanLevels + c], 0, vocab - 1) + offset);
            offset += vocab;
        }

        encoderRows->update(rows, sizeof(rows));
    }

    void step(const Conditioning& conditioning,
              const Sampling& sampling,
              std::span<std::int32_t> uniqueIds,
              std::span<std::int32_t> codes,
              std::span<const std::int32_t> forcedIds)
    {
#if defined(__APPLE__)
        // Each frame's Metal objects released with the frame: without it
        // they pile up in a tight loop and pass timings stop coming back.
        auto pool = eacp::ObjC::AutoReleasePool {};
#endif

        auto start = Clock::now();
        auto forcing = false;
        uploadInputs(conditioning, sampling, forcedIds, forcing);

        auto encodeStart = Clock::now();
        dispatches = 0;
        auto commands = device.makeCommandBuffer();

        if (timedPasses)
        {
            {
                auto pass = commands.beginCompute("encoder");
                recordEncoder(pass);
            }
            {
                auto pass = commands.beginCompute("temporal");
                recordTemporal(pass);
            }
            {
                auto pass = commands.beginCompute("depth");
                recordDepth(pass, sampling, forcing);
            }
        }
        else
        {
            auto pass = commands.beginCompute("depthformer");
            recordEncoder(pass);
            recordTemporal(pass);
            recordDepth(pass, sampling, forcing);
        }

        stats.encodeMilliseconds = millisecondsSince(encodeStart);
        commands.commit();

        std::uint32_t sampled[levels];
        tokens->read(sampled, sizeof(sampled));

        stats.wallMilliseconds = millisecondsSince(start);
        stats.dispatches = dispatches;
        stats.commandBuffers = 1;

        const auto& timings = commands.timings();
        stats.gpuMilliseconds = timings.milliseconds;
        stats.encoderMilliseconds = stats.temporalMilliseconds = stats.depthMilliseconds = 0.0;

        for (const auto& passTiming: timings.passes)
        {
            if (passTiming.label == "encoder")
                stats.encoderMilliseconds = passTiming.milliseconds;
            else if (passTiming.label == "temporal")
                stats.temporalMilliseconds = passTiming.milliseconds;
            else if (passTiming.label == "depth")
                stats.depthMilliseconds = passTiming.milliseconds;
        }

        for (auto l = 0; l < levels; ++l)
        {
            auto id = (std::int32_t) sampled[l];

            if (l < (int) uniqueIds.size())
                uniqueIds[(std::size_t) l] = id;

            if (l < (int) codes.size())
                codes[(std::size_t) l] = (id - reservedTokens) % codebookSize;
        }

        ++steps;
    }
};

Depthformer::Conditioning::Conditioning()
{
    tokens.fill(maskedConditionToken);
}

void Depthformer::Conditioning::setMusicCoCa(std::span<const int> rawCodes, int maskedTailLevels)
{
    for (auto l = 0; l < 12; ++l)
    {
        auto raw = l < (int) rawCodes.size() ? rawCodes[(std::size_t) l] : -1;
        auto masked = raw < 0 || l >= 12 - maskedTailLevels;
        tokens[(std::size_t) l] = masked ? maskedConditionToken : raw + conditionOffset;
    }
}

int Depthformer::cfgToken(float value, float step, int maxBin)
{
    // f32 throughout, as the graph's MLX ops are; nearbyint rounds half to
    // even under the default rounding mode, as mx.round does.
    constexpr auto minimum = -1.f;
    auto maximum = (float) (-1.0 + (double) step * maxBin);
    auto clamped = std::clamp(value, minimum, maximum);
    auto bin = std::nearbyint((clamped - minimum) / step);
    bin = std::clamp(bin, 0.f, (float) maxBin);
    return (int) bin + conditionOffset;
}

std::array<std::int32_t, Depthformer::encoderChannels>
    Depthformer::encoderIds(const Conditioning& conditioning)
{
    auto ids = std::array<std::int32_t, encoderChannels> {};
    std::copy(conditioning.tokens.begin(), conditioning.tokens.end(), ids.begin());
    ids[conditionTokenCount] = cfgToken(conditioning.cfgMusicCoCa, 0.2f, 40);
    ids[conditionTokenCount + 1] = cfgToken(conditioning.cfgNotes, 0.2f, 40);
    ids[conditionTokenCount + 2] = cfgToken(conditioning.cfgDrums, 1.f, 8);
    return ids;
}

Depthformer::Depthformer(const SafeTensorsFile& weights)
    : Depthformer(weights, eacp::GPU::Device::shared())
{
}

Depthformer::Depthformer(const SafeTensorsFile& weights, eacp::GPU::Device& device)
    : state(std::make_unique<State>(weights, device))
{
    state->loadWeights();
    state->makeBuffers();
    state->prepareKernels();
    state->reset(0);
}

Depthformer::~Depthformer() = default;

int Depthformer::alignedCopyCount() const
{
    return (int) state->alignedCopies.size();
}

void Depthformer::reset(std::uint64_t seed)
{
    state->reset(seed);
}

void Depthformer::step(const Conditioning& conditioning,
                       const Sampling& sampling,
                       std::span<std::int32_t> uniqueIds,
                       std::span<std::int32_t> codes,
                       std::span<const std::int32_t> forced)
{
    state->step(conditioning, sampling, uniqueIds, codes, forced);
}

int Depthformer::stepCount() const
{
    return state->steps;
}

void Depthformer::setPreviousCodes(std::span<const std::int32_t> codes)
{
    state->setPreviousCodes(codes);
}

void Depthformer::advance(const Conditioning& conditioning, std::span<const std::int32_t> codes)
{
    state->advance(conditioning, codes);
}

std::vector<std::uint8_t> Depthformer::saveState() const
{
    return state->saveState();
}

bool Depthformer::loadState(std::span<const std::uint8_t> bytes, std::string& error)
{
    return state->loadState(bytes, error);
}

void Depthformer::reseed(std::uint64_t seed)
{
    state->random.seed(seed);
}

void Depthformer::setCapture(bool shouldCapture)
{
    state->capture = shouldCapture;
}

void Depthformer::setProbeLayer(int layer)
{
    state->probeLayer = layer;
}

Vector<float> Depthformer::readProbe(int index) const
{
    return readFloats(*state->probes[index], index == 13 ? temporalFfn : temporalDim);
}

void Depthformer::setTimedPasses(bool shouldTime)
{
    state->timedPasses = shouldTime;
}

const Depthformer::Stats& Depthformer::lastStats() const
{
    return state->stats;
}

Vector<float> Depthformer::read(Tap tap) const
{
    const auto& s = *state;

    switch (tap)
    {
        case Tap::EncoderOut:
            return readFloats(*s.encoderOut, encoderDim);
        case Tap::TemporalInput:
            return readFloats(*s.tapTemporalInput, temporalDim);
        case Tap::TemporalOut:
            return readFloats(*s.depthInput, temporalDim);
        case Tap::TemporalLayers:
            return readFloats(*s.tapLayers, temporalLayers * temporalDim);
        case Tap::Layer0SelfAttn:
            return readFloats(*s.tapSelf, temporalDim);
        case Tap::Layer0CrossAttn:
            return readFloats(*s.tapCross, temporalDim);
        case Tap::Layer0Ffn:
            return readFloats(*s.tapFfn, temporalDim);
        case Tap::DepthInput:
            return readFloats(*s.depthInput, levels * temporalDim);
        case Tap::DepthHidden:
            return readFloats(*s.depthHidden, levels * depthDim);
        case Tap::DepthLogits:
            return readFloats(*s.logits, levels * window);
    }

    return {};
}
} // namespace MRT::EDSL
