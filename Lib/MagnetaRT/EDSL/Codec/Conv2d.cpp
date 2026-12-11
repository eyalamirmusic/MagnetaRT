#include "Conv2d.h"

#include <algorithm>
#include <cassert>

namespace MRT::EDSL
{
Conv2dShape Conv2dShape::spectroStream(int batch,
                                       int newFrames,
                                       int freq,
                                       int inputChannelCount,
                                       int outputChannelCount,
                                       int kernelTimeSize,
                                       int kernelFreqSize,
                                       int dilationTimeRate,
                                       int dilationFreqRate)
{
    auto shape = Conv2dShape {};
    auto padding = spectroStreamFreqPadding(kernelFreqSize, 1, dilationFreqRate);

    shape.batch = batch;
    shape.inputTime = newFrames + causalConvHistory(kernelTimeSize, dilationTimeRate);
    shape.inputFreq = freq;
    shape.inputChannels = inputChannelCount;
    shape.outputChannels = outputChannelCount;
    shape.kernelTime = kernelTimeSize;
    shape.kernelFreq = kernelFreqSize;
    shape.dilationTime = dilationTimeRate;
    shape.dilationFreq = dilationFreqRate;
    shape.freqPadLeft = padding.left;
    shape.freqPadRight = padding.right;
    return shape;
}

Conv2dShape Conv2dShape::pointwise(
    int batch, int time, int freq, int inputChannelCount, int outputChannelCount)
{
    auto shape = Conv2dShape {};
    shape.batch = batch;
    shape.inputTime = time;
    shape.inputFreq = freq;
    shape.inputChannels = inputChannelCount;
    shape.outputChannels = outputChannelCount;
    return shape;
}

ConvTranspose2dShape ConvTranspose2dShape::spectroStream(int batch,
                                                         int newFrames,
                                                         int freq,
                                                         int inputChannelCount,
                                                         int outputChannelCount,
                                                         int kernelTimeSize,
                                                         int kernelFreqSize,
                                                         int strideTimeRate,
                                                         int strideFreqRate)
{
    auto shape = ConvTranspose2dShape {};
    auto history = causalTransposeHistory(kernelTimeSize, strideTimeRate, 1);

    shape.batch = batch;
    shape.inputTime = newFrames + history;
    shape.inputFreq = freq;
    shape.inputChannels = inputChannelCount;
    shape.outputChannels = outputChannelCount;
    shape.kernelTime = kernelTimeSize;
    shape.kernelFreq = kernelFreqSize;
    shape.strideTime = strideTimeRate;
    shape.strideFreq = strideFreqRate;
    shape.timeOffset = history * strideTimeRate;
    shape.freqOffset = sameTransposeFreqOffset(kernelFreqSize, strideFreqRate, 1);
    shape.outputTime = newFrames * strideTimeRate;
    shape.outputFreq = freq * strideFreqRate;
    return shape;
}

// Both shapes resolved to what the kernel reads.
struct Conv2d::Geometry
{
    int batch = 1;
    int inputTime = 1;
    int inputFreq = 1;
    int inputChannels = 1;
    int outputTime = 1;
    int outputFreq = 1;
    int outputChannels = 1;
    int kernelTime = 1;
    int kernelFreq = 1;
    int strideTime = 1;
    int strideFreq = 1;
    int dilationTime = 1;
    int dilationFreq = 1;
    int timeOffset = 0;
    int freqOffset = 0;
    ActivationStrides input;
    ActivationStrides output;
    ActivationStrides residual;
    int residualTimeRate = 1;
    int residualFreqRate = 1;
};

Conv2d::Conv2d(Options optionsToUse)
    : ComputeProgram({threads, 1, 1})
    , options(optionsToUse)
{
    assert(!(options.splitK && options.addResidual));
    compile();
}

void Conv2d::reflectMembers(eacp::GPU::ShaderVisitor& visitor)
{
    visitor("input", input);
    visitor("weight", weight);

    if (!options.splitK)
        visitor("bias", bias);

    if (options.addResidual)
        visitor("residual", residual);

    if (options.splitK)
    {
        visitor("splitCount", splitCount);
        visitor("splitLength", splitLength);
        visitor("batchCount", batchCount);
    }

    visitor("output", output);
    visitor("rowCount", rowCount);
    visitor("innerCount", innerCount);
    visitor("inputTime", inputTime);
    visitor("inputFreq", inputFreq);
    visitor("inputChannels", inputChannels);
    visitor("outputFreq", outputFreq);
    visitor("outputChannels", outputChannels);
    visitor("kernelTime", kernelTime);
    visitor("kernelFreq", kernelFreq);
    visitor("strideTime", strideTime);
    visitor("strideFreq", strideFreq);
    visitor("dilationTime", dilationTime);
    visitor("dilationFreq", dilationFreq);
    visitor("timeOffset", timeOffset);
    visitor("freqOffset", freqOffset);
    visitor("inputBatchStride", inputBatchStride);
    visitor("inputPixelStride", inputPixelStride);
    visitor("outputBatchStride", outputBatchStride);
    visitor("outputPixelStride", outputPixelStride);

    if (options.addResidual)
    {
        visitor("residualBatchStride", residualBatchStride);
        visitor("residualPixelStride", residualPixelStride);
        visitor("residualFreq", residualFreq);
        visitor("residualTimeRate", residualTimeRate);
        visitor("residualFreqRate", residualFreqRate);
    }
}

void Conv2d::setShape(const Conv2dShape& shape, int splits)
{
    assert(options.kind == Kind::Forward);

    auto geometry = Geometry {};
    geometry.batch = shape.batch;
    geometry.inputTime = shape.inputTime;
    geometry.inputFreq = shape.inputFreq;
    geometry.inputChannels = shape.inputChannels;
    geometry.outputTime = shape.outputTime();
    geometry.outputFreq = shape.outputFreq();
    geometry.outputChannels = shape.outputChannels;
    geometry.kernelTime = shape.kernelTime;
    geometry.kernelFreq = shape.kernelFreq;
    geometry.strideTime = shape.strideTime;
    geometry.strideFreq = shape.strideFreq;
    geometry.dilationTime = shape.dilationTime;
    geometry.dilationFreq = shape.dilationFreq;
    geometry.freqOffset = shape.freqPadLeft;
    geometry.input = shape.input;
    geometry.output = shape.output;
    geometry.residual = shape.residual;
    geometry.residualTimeRate = shape.residualTimeRate;
    geometry.residualFreqRate = shape.residualFreqRate;
    apply(geometry, splits);
}

void Conv2d::setShape(const ConvTranspose2dShape& shape, int splits)
{
    assert(options.kind == Kind::Transposed);

    auto geometry = Geometry {};
    geometry.batch = shape.batch;
    geometry.inputTime = shape.inputTime;
    geometry.inputFreq = shape.inputFreq;
    geometry.inputChannels = shape.inputChannels;
    geometry.outputTime = shape.outputTime;
    geometry.outputFreq = shape.outputFreq;
    geometry.outputChannels = shape.outputChannels;
    geometry.kernelTime = shape.kernelTime;
    geometry.kernelFreq = shape.kernelFreq;
    geometry.strideTime = shape.strideTime;
    geometry.strideFreq = shape.strideFreq;
    geometry.dilationTime = shape.dilationTime;
    geometry.dilationFreq = shape.dilationFreq;
    geometry.timeOffset = shape.timeOffset;
    geometry.freqOffset = shape.freqOffset;
    geometry.input = shape.input;
    geometry.output = shape.output;
    geometry.residual = shape.residual;
    geometry.residualTimeRate = shape.residualTimeRate;
    geometry.residualFreqRate = shape.residualFreqRate;
    apply(geometry, splits);
}

int Conv2d::suggestedSplits(int groups, int inner)
{
    constexpr auto targetGroups = 256;
    constexpr auto minimumSlabsPerSplit = 8;

    auto slabs = (inner + innerTile - 1) / innerTile;
    auto splits = 1;

    while (groups * splits * 2 <= targetGroups && slabs / (splits * 2) >= minimumSlabsPerSplit)
        splits *= 2;

    return splits;
}

int Conv2d::suggestedSplits(const Conv2dShape& shape)
{
    auto rows = shape.outputTime() * shape.outputFreq();
    auto groups = shape.batch * ((rows + tile - 1) / tile)
                  * ((shape.outputChannels + tile - 1) / tile);
    return suggestedSplits(groups,
                           shape.kernelTime * shape.kernelFreq * shape.inputChannels);
}

int Conv2d::suggestedSplits(const ConvTranspose2dShape& shape)
{
    auto rows = shape.outputTime * shape.outputFreq;
    auto groups = shape.batch * ((rows + tile - 1) / tile)
                  * ((shape.outputChannels + tile - 1) / tile);
    return suggestedSplits(groups,
                           shape.kernelTime * shape.kernelFreq * shape.inputChannels);
}

std::int64_t Conv2d::partialCount() const
{
    return currentPartials;
}

void Conv2d::apply(const Geometry& g, int splits)
{
    assert(splits == 1 || options.splitK);
    auto dense = [](ActivationStrides strides, int time, int freq, int channels)
    {
        if (strides.pixel == 0)
            strides.pixel = channels;

        if (strides.batch == 0)
            strides.batch = time * freq * strides.pixel;

        return strides;
    };

    auto in = dense(g.input, g.inputTime, g.inputFreq, g.inputChannels);
    auto out = dense(g.output, g.outputTime, g.outputFreq, g.outputChannels);
    auto residualTime = g.outputTime / g.residualTimeRate;
    auto residualFreqCount = g.outputFreq / g.residualFreqRate;
    auto res = dense(g.residual, residualTime, residualFreqCount, g.outputChannels);

    auto rows = g.outputTime * g.outputFreq;
    auto inner = g.kernelTime * g.kernelFreq * g.inputChannels;

    rowCount = (unsigned) rows;
    innerCount = (unsigned) inner;
    inputTime = (unsigned) g.inputTime;
    inputFreq = (unsigned) g.inputFreq;
    inputChannels = (unsigned) g.inputChannels;
    outputFreq = (unsigned) g.outputFreq;
    outputChannels = (unsigned) g.outputChannels;
    kernelTime = (unsigned) g.kernelTime;
    kernelFreq = (unsigned) g.kernelFreq;
    strideTime = (unsigned) g.strideTime;
    strideFreq = (unsigned) g.strideFreq;
    dilationTime = (unsigned) g.dilationTime;
    dilationFreq = (unsigned) g.dilationFreq;
    timeOffset = (unsigned) g.timeOffset;
    freqOffset = (unsigned) g.freqOffset;
    inputBatchStride = (unsigned) in.batch;
    inputPixelStride = (unsigned) in.pixel;
    outputBatchStride = (unsigned) out.batch;
    outputPixelStride = (unsigned) out.pixel;
    residualBatchStride = (unsigned) res.batch;
    residualPixelStride = (unsigned) res.pixel;
    residualFreq = (unsigned) residualFreqCount;
    residualTimeRate = (unsigned) g.residualTimeRate;
    residualFreqRate = (unsigned) g.residualFreqRate;

    // Whole slabs a split, so no slab straddles two of them.
    auto slabs = (inner + innerTile - 1) / innerTile;
    splits = std::clamp(splits, 1, std::max(1, slabs));
    auto slabsPerSplit = (slabs + splits - 1) / splits;
    splits = (slabs + slabsPerSplit - 1) / slabsPerSplit;

    splitCount = (unsigned) splits;
    splitLength = (unsigned) (slabsPerSplit * innerTile);
    batchCount = (unsigned) g.batch;
    currentPartials = (std::int64_t) splits * g.batch * rows * g.outputChannels;

    reduceSizes = {rows,
                   g.outputFreq,
                   g.outputChannels,
                   g.batch,
                   splits,
                   out,
                   res,
                   residualFreqCount,
                   g.residualTimeRate,
                   g.residualFreqRate};

    auto rowTiles = (rows + tile - 1) / tile;
    auto columnTiles = (g.outputChannels + tile - 1) / tile;
    currentGrid = {columnTiles * threads, splits * g.batch * rowTiles};

    if (rows <= 0 || inner <= 0 || g.batch <= 0)
        currentGrid = {};
}

void Conv2d::dispatch(ComputePass& pass, const Conv2dShape& shape, int splits)
{
    setShape(shape, splits);

    if (currentGrid.width > 0 && currentGrid.height > 0)
        pass.dispatch(*this, currentGrid.width, currentGrid.height);
}

void Conv2d::dispatch(ComputePass& pass, const ConvTranspose2dShape& shape, int splits)
{
    setShape(shape, splits);

    if (currentGrid.width > 0 && currentGrid.height > 0)
        pass.dispatch(*this, currentGrid.width, currentGrid.height);
}

// One element of the A slab: the activation a tap of an output position reads,
// or zero where the tap falls in padding, between the phases of a transposed
// conv, or past the inner dimension. Every index is unsigned and shifted so it
// never goes negative; the out-of-range read is redirected to element 0 rather
// than issued, and the value it brings back is discarded.
Float Conv2d::stagedActivation(const UInt& inputBase,
                               const UInt& outTime,
                               const UInt& outFreq,
                               const UInt& tapTime,
                               const UInt& tapFreq,
                               const UInt& channel,
                               const Bool& inside)
{
    auto valid = var(inside);
    auto time = var(0u);
    auto freq = var(0u);

    if (options.kind == Kind::Forward)
    {
        auto shiftedFreq = outFreq * strideFreq + tapFreq * dilationFreq;

        time = outTime * strideTime + tapTime * dilationTime;
        freq = shiftedFreq - freqOffset;
        valid = valid.get() && time.get() < inputTime && shiftedFreq >= freqOffset
                && shiftedFreq < inputFreq + freqOffset;
    }
    else
    {
        // i * st + a * dt == t + timeOffset, shifted by the kernel's extent so
        // the left side never goes below zero.
        auto timeExtent = (kernelTime - 1u) * dilationTime;
        auto freqExtent = (kernelFreq - 1u) * dilationFreq;
        auto shiftedTime = outTime + timeOffset + timeExtent - tapTime * dilationTime;
        auto shiftedFreq = outFreq + freqOffset + freqExtent - tapFreq * dilationFreq;
        auto timePhase = shiftedTime - timeExtent;
        auto freqPhase = shiftedFreq - freqExtent;

        time = timePhase / strideTime;
        freq = freqPhase / strideFreq;
        valid = valid.get() && shiftedTime >= timeExtent && shiftedFreq >= freqExtent
                && timePhase % strideTime == 0u && freqPhase % strideFreq == 0u
                && time.get() < inputTime && freq.get() < inputFreq;
    }

    auto at = inputBase + (time.get() * inputFreq + freq.get()) * inputPixelStride
              + channel;
    auto value = input[select(valid.get(), at, 0u)];
    auto activated = options.applyEluToInput ? elu(value) : value;

    return select(valid.get(), activated, 0.f);
}

void Conv2d::define()
{
    constexpr auto tileWidth = (unsigned) tile;
    constexpr auto slab = (unsigned) innerTile;
    constexpr auto side = (unsigned) fragment;

    auto lane = localPosition().x;
    auto group = groupPosition();
    auto simd = simdGroupIndex();

    auto rowTiles = (rowCount + (tileWidth - 1u)) / tileWidth;
    auto split = var(0u);
    auto batchTile = var(group.y);

    if (options.splitK)
    {
        auto perSplit = batchCount * rowTiles;
        split = group.y / perSplit;
        batchTile = group.y % perSplit;
    }

    auto batch = batchTile.get() / rowTiles;
    auto m0 = (batchTile.get() % rowTiles) * tileWidth;
    auto n0 = group.x * tileWidth;

    auto rowOffset = (simd % 2u) * 32u;
    auto columnOffset = (simd / 2u) * 16u;

    auto staging = shared<Float>(tileElements);
    auto slabStride = unsignedInteger(slab);
    auto tileStride = unsignedInteger(tileWidth);

    // Four threads a row of the tile, eight consecutive k each: 256 threads
    // stage the 64 x 32 A slab and the 32 x 64 B slab exactly. A row past the
    // shape is clamped onto the last one; it is computed and never stored.
    auto loadRow = lane / 4u;
    auto loadDepth = (lane % 4u) * 8u;

    auto row = min(m0 + loadRow, rowCount - 1u);
    auto outTime = var(row / outputFreq);
    auto outFreq = var(row % outputFreq);
    auto inputBase = var(batch * inputBatchStride);
    auto weightRow = var(min(n0 + loadRow, outputChannels - 1u) * innerCount);

    SimdMatrix accumulators[rowFragments * columnFragments];

    for (auto& accumulator: accumulators)
        accumulator = simdMatrix();

    auto k0 = var(0u);
    auto kEnd = var(innerCount);

    if (options.splitK)
    {
        k0 = split.get() * splitLength;
        kEnd = min(innerCount, k0.get() + splitLength);
    }

    loop(k0.get() < kEnd.get(),
         [&]
         {
             // k = (tapTime * kernelFreq + tapFreq) * inputChannels + channel,
             // decomposed once a slab and then walked: the eight k a thread
             // stages are consecutive, so each step is a carry, not a division.
             auto kStart = k0.get() + loadDepth;
             auto tap = kStart / inputChannels;
             auto channel = var(kStart % inputChannels);
             auto tapTime = var(tap / kernelFreq);
             auto tapFreq = var(tap % kernelFreq);

             for (auto i = 0u; i < 8u; ++i)
             {
                 auto k = kStart + i;
                 auto inside = k < innerCount;
                 auto at = min(k, innerCount - 1u);

                 write(staging,
                       loadRow * slab + loadDepth + i,
                       stagedActivation(inputBase.get(),
                                        outTime.get(),
                                        outFreq.get(),
                                        tapTime.get(),
                                        tapFreq.get(),
                                        channel.get(),
                                        inside));

                 write(staging,
                       columnSlabBase + (loadDepth + i) * tileWidth + loadRow,
                       select(inside, weight[weightRow.get() + at], 0.f));

                 if (i + 1u < 8u)
                 {
                     // An expression reading a var is evaluated where it is
                     // used, not where it is written, so the carries are held
                     // in vars of their own before the walk's vars change.
                     auto one = unsignedInteger(1u);
                     auto zero = unsignedInteger(0u);
                     auto nextChannel = var(channel.get() + 1u);
                     auto channelWraps = var(nextChannel.get() == inputChannels);
                     auto nextFreq =
                         var(tapFreq.get() + select(channelWraps.get(), one, zero));
                     auto freqWraps = var(nextFreq.get() == kernelFreq);

                     channel = select(channelWraps.get(), zero, nextChannel.get());
                     tapFreq = select(freqWraps.get(), zero, nextFreq.get());
                     tapTime = tapTime.get() + select(freqWraps.get(), one, zero);
                 }
             }

             barrier();

             for (auto kk = 0u; kk < slab; kk += side)
             {
                 SimdMatrix left[rowFragments];
                 SimdMatrix right[columnFragments];

                 for (auto i = 0u; i < (unsigned) rowFragments; ++i)
                     left[i] = simdMatrix(
                         staging, (rowOffset + i * side) * slab + kk, slabStride);

                 for (auto j = 0u; j < (unsigned) columnFragments; ++j)
                     right[j] = simdMatrix(staging,
                                           columnSlabBase + kk * tileWidth
                                               + columnOffset + j * side,
                                           tileStride);

                 for (auto i = 0u; i < (unsigned) rowFragments; ++i)
                     for (auto j = 0u; j < (unsigned) columnFragments; ++j)
                         multiplyAccumulate(
                             accumulators[i * columnFragments + j], left[i], right[j]);
             }

             barrier();
             k0 += slab;
         });

    // The tile of C goes out through the staging array, element by element,
    // which is where the bias, the residual and the guard are applied.
    for (auto i = 0u; i < (unsigned) rowFragments; ++i)
        for (auto j = 0u; j < (unsigned) columnFragments; ++j)
            write(staging,
                  (rowOffset + i * side) * tileWidth + columnOffset + j * side,
                  tileStride,
                  accumulators[i * columnFragments + j]);

    barrier();

    for (auto i = 0u; i < (unsigned) (tile * tile / threads); ++i)
    {
        auto index = lane + i * (unsigned) threads;
        auto m = m0 + index / tileWidth;
        auto n = n0 + index % tileWidth;

        if (options.splitK)
        {
            ifThen(m < rowCount && n < outputChannels,
                   [&]
                   {
                       write(output,
                             ((split.get() * batchCount + batch) * rowCount + m)
                                     * outputChannels
                                 + n,
                             staging[index]);
                   });
            continue;
        }

        ifThen(m < rowCount && n < outputChannels,
               [&]
               {
                   auto value = var(staging[index] + bias[n]);

                   if (options.addResidual)
                   {
                       auto time = m / outputFreq;
                       auto freq = m % outputFreq;
                       auto at = batch * residualBatchStride
                                 + ((time / residualTimeRate) * residualFreq
                                    + freq / residualFreqRate)
                                       * residualPixelStride
                                 + n;

                       value += residual[at];
                   }

                   write(output,
                         batch * outputBatchStride + m * outputPixelStride + n,
                         value.get());
               });
    }
}

Conv2dSplitReduce::Conv2dSplitReduce(bool addResidualToUse)
    : ComputeProgram({256, 1, 1})
    , addResidual(addResidualToUse)
{
    compile();
}

void Conv2dSplitReduce::reflectMembers(eacp::GPU::ShaderVisitor& visitor)
{
    visitor("partials", partials);
    visitor("bias", bias);

    if (addResidual)
        visitor("residual", residual);

    visitor("output", output);
    visitor("rowCount", rowCount);
    visitor("outputFreq", outputFreq);
    visitor("outputChannels", outputChannels);
    visitor("batchCount", batchCount);
    visitor("splitCount", splitCount);
    visitor("outputBatchStride", outputBatchStride);
    visitor("outputPixelStride", outputPixelStride);

    if (addResidual)
    {
        visitor("residualBatchStride", residualBatchStride);
        visitor("residualPixelStride", residualPixelStride);
        visitor("residualFreq", residualFreq);
        visitor("residualTimeRate", residualTimeRate);
        visitor("residualFreqRate", residualFreqRate);
    }
}

void Conv2dSplitReduce::setFrom(const Conv2d& conv)
{
    const auto& s = conv.reduceSizes;

    rowCount = (unsigned) s.rows;
    outputFreq = (unsigned) s.outputFreq;
    outputChannels = (unsigned) s.outputChannels;
    batchCount = (unsigned) s.batch;
    splitCount = (unsigned) s.splits;
    outputBatchStride = (unsigned) s.output.batch;
    outputPixelStride = (unsigned) s.output.pixel;
    residualBatchStride = (unsigned) s.residual.batch;
    residualPixelStride = (unsigned) s.residual.pixel;
    residualFreq = (unsigned) s.residualFreq;
    residualTimeRate = (unsigned) s.residualTimeRate;
    residualFreqRate = (unsigned) s.residualFreqRate;
    elements = s.rows * s.outputChannels * s.batch;
}

int Conv2dSplitReduce::elementCount() const
{
    return elements;
}

void Conv2dSplitReduce::dispatch(ComputePass& pass)
{
    if (elements > 0)
        pass.dispatch(*this, elements, 1);
}

void Conv2dSplitReduce::define()
{
    auto index = threadPosition().x;
    auto perBatch = rowCount * outputChannels;
    auto total = batchCount * perBatch;

    ifThen(index < total,
           [&]
           {
               auto batch = index / perBatch;
               auto within = index % perBatch;
               auto m = within / outputChannels;
               auto n = within % outputChannels;

               // Split order, as one unsplit kernel would have accumulated
               // the slabs (each split's own slabs still in order).
               auto sum = var(0.f);
               auto split = var(0u);

               loop(split.get() < splitCount,
                    [&]
                    {
                        sum += partials[split.get() * total + index];
                        split += 1u;
                    });

               auto value = var(sum.get() + bias[n]);

               if (addResidual)
               {
                   auto time = m / outputFreq;
                   auto freq = m % outputFreq;
                   auto at = batch * residualBatchStride
                             + ((time / residualTimeRate) * residualFreq
                                + freq / residualFreqRate)
                                   * residualPixelStride
                             + n;

                   value += residual[at];
               }

               write(output, batch * outputBatchStride + m * outputPixelStride + n, value.get());
           });
}
} // namespace MRT::EDSL
