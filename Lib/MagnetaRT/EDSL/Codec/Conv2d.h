#pragma once

#include "Elu.h"

namespace MRT::EDSL
{
using eacp::GPU::SimdMatrix;

// SpectroStream's 2D convolutions, forward and transposed, as one implicit-GEMM
// kernel over channels-last activations.
//
// Layouts (all float32, row-major):
//
//   activations  [batch][time][freq][channel]. Channel is innermost and
//                contiguous; the batch and the (time, freq) position are
//                addressed through a pair of strides (ActivationStrides), so a
//                kernel can read one group's channel block out of a wider
//                tensor or write its output into one — BatchedParallelChannels'
//                split (group g = channels [g*C, (g+1)*C)) and its CONCAT
//                (modeling.py:432-454) without a copy. Dense by default.
//   weight       [outputChannels][kernelTime][kernelFreq][inputChannels], the
//                layout MLX stores Conv2d and ConvTranspose2d kernels in
//                (mx.conv2d / mx.conv_transpose2d weight (C_out, KH, KW, C_in)),
//                so a loader hands the checkpoint's bytes over as they are.
//   bias         [outputChannels]. Always applied; bind zeros for none.
//   residual     optional, [batch][time / rt][freq / rf][outputChannels]: added
//                to the output after the bias, read at the nearest-neighbour
//                position, so the residual unit's shortcut can stay at its
//                pre-Upsample2D resolution (sequence_layers' Upsample2D is
//                mx.repeat along time then frequency — nearest).
//
// The product is C[m, n] = sum_k A[m, k] * W[n, k] with m the output (time,
// freq) position, n the output channel and k = (tapTime, tapFreq, inputChannel)
// in the weight's own order, so W is the weight buffer read as written.
//
// Forward (Kind::Forward), cross-correlation as mx.conv2d computes it:
//
//   out[b, t, f, n] = bias[n] + sum_{a, c, ci} w[n, a, c, ci]
//                     * act(in[b, t*st + a*dt, f*sf + c*df - freqPadLeft, ci])
//
// 'valid' in time — the caller hands an input whose first frames are the
// streaming history (the last (kt-1)*dt frames of the previous call, zeros at
// the start of a stream), so out[t] lines up with the input's t-th frame after
// that history — and zero-padded in frequency by freqPadLeft / freqPadRight.
//
// Transposed (Kind::Transposed), the textbook scatter mx.conv_transpose2d
// computes (checked against it: y[i*s + k] += w[k] x[i]), written as a gather:
//
//   out[b, t, f, n] = bias[n] + sum over (a, c, ci) and the input (i, j) with
//                     i*st + a*dt == t + timeOffset and
//                     j*sf + c*df == f + freqOffset
//                     of w[n, a, c, ci] * act(in[b, i, j, ci])
//
// so timeOffset / freqOffset are how many leading samples of the full
// (uncropped) transposed output are cropped away. Out-of-range taps contribute
// zero. For SpectroStream's causal time axis the input again carries its
// history (causalTransposeHistory frames) and timeOffset = history * st; the
// frequency axis is 'same' (sameTransposeFreqOffset). This is exactly the
// overlap-add buffer sequence_layers' streaming step keeps (convolution.py,
// BaseConvTranspose.step), recomputed from the inputs that produced it rather
// than carried: the same terms, a different summation order.
//
// act() is the identity, or ELU when the kernel is built with applyEluToInput,
// which is the pre-activation every decoder conv has (pre_activated_conv2d,
// modeling.py:71-120). It applies to the history frames too, which is right as
// long as the caller keeps the history pre-activation: a zero-initialised
// history then activates to elu(0) = 0, sequence_layers' zero initial state.
//
// The kernel is the SIMD-group-matrix product of Whisper's SimdTiledMatMul: a
// 256-thread group owns a 64 x 64 tile of C, eight SIMD groups of 32 x 16 each,
// the inner dimension in slabs of 32 staged through threadgroup memory, the A
// slab gathered from the activations (padding, stride, dilation, transposed
// phase, ELU) as it is staged. On Metal each fragment operation is one
// simdgroup instruction; on D3D12 / Vulkan / the CPU interpreter eacp lowers it
// to a correct (slower) emulation, so the kernel is portable as written.
//
// Dispatch: dispatch(pass, shape) with a Conv2dShape or a ConvTranspose2dShape
// matching the kind the kernel was built with. All sizes are uniforms: one
// compiled kernel per (kind, ELU, residual) combination serves every layer.
struct ActivationStrides
{
    // 0 means dense: batch = time * freq * channels, pixel = channels.
    int batch = 0;
    int pixel = 0;
};

constexpr int effectiveKernel(int kernel, int dilation)
{
    return (kernel - 1) * dilation + 1;
}

// SpectroStream's own frequency padding for a forward Conv2D: modeling.py:47-48,
//   pad = max((k - 1) * d + 1 - s, 0); (pad // 2, pad - pad // 2).
struct FreqPadding
{
    int left = 0;
    int right = 0;
};

constexpr FreqPadding spectroStreamFreqPadding(int kernel, int stride, int dilation)
{
    auto pad = effectiveKernel(kernel, dilation) - stride;
    pad = pad > 0 ? pad : 0;
    return {pad / 2, pad - pad / 2};
}

// How many input frames of history a causal stride-1 Conv2D reads before the
// first new frame: (k - 1) * d. sequence_layers' 'semicausal' time padding,
// which modeling.py:58 maps 'causal' to, is the same thing at stride 1 (the
// only time stride a decoder Conv2D has).
constexpr int causalConvHistory(int kernel, int dilation)
{
    return (kernel - 1) * dilation;
}

// sequence_layers' 'same' transpose padding (convolution.py,
// transpose_conv_explicit_padding): pad_left = ek - 1 when s > ek - 1, else
// ceil((ek + s - 2) / 2), and the raw mx.conv_transpose output is cropped by
// ek - 1 - pad_left at the front. Output length is in * s.
constexpr int sameTransposeFreqOffset(int kernel, int stride, int dilation)
{
    auto ek = effectiveKernel(kernel, dilation);
    auto padAmount = ek + stride - 2;
    auto padLeft = stride > ek - 1 ? ek - 1 : (padAmount + 1) / 2;
    return ek - 1 - padLeft;
}

// The input frames of history a causal transposed conv needs so that every
// output of the new frames is complete: ceil(max(ek - s, 0) / s). The state
// sequence_layers keeps is ek - s output frames (BaseConvTranspose
// ._buffer_width); this many input frames regenerate it.
constexpr int causalTransposeHistory(int kernel, int stride, int dilation)
{
    auto overhang = effectiveKernel(kernel, dilation) - stride;
    return overhang > 0 ? (overhang + stride - 1) / stride : 0;
}

struct Conv2dShape
{
    int batch = 1;
    int inputTime = 1;
    int inputFreq = 1;
    int inputChannels = 1;
    int outputChannels = 1;

    int kernelTime = 1;
    int kernelFreq = 1;
    int strideTime = 1;
    int strideFreq = 1;
    int dilationTime = 1;
    int dilationFreq = 1;

    int freqPadLeft = 0;
    int freqPadRight = 0;

    ActivationStrides input;
    ActivationStrides output;
    ActivationStrides residual;

    // The nearest-neighbour upsampling the residual is read through.
    int residualTimeRate = 1;
    int residualFreqRate = 1;

    // 'valid' in time over an input that includes its history.
    int outputTime() const
    {
        return (inputTime - effectiveKernel(kernelTime, dilationTime)) / strideTime
               + 1;
    }

    int outputFreq() const
    {
        return (inputFreq + freqPadLeft + freqPadRight
                - effectiveKernel(kernelFreq, dilationFreq))
                   / strideFreq
               + 1;
    }

    // A stride-1 decoder conv over newFrames frames plus its history, padded
    // in frequency the way modeling.py's conv2d() pads.
    static Conv2dShape spectroStream(int batch,
                                     int newFrames,
                                     int freq,
                                     int inputChannels,
                                     int outputChannels,
                                     int kernelTime,
                                     int kernelFreq,
                                     int dilationTime = 1,
                                     int dilationFreq = 1);

    // A 1x1 conv, which is a dense layer over the channels of every position.
    static Conv2dShape pointwise(
        int batch, int time, int freq, int inputChannels, int outputChannels);
};

struct ConvTranspose2dShape
{
    int batch = 1;
    int inputTime = 1;
    int inputFreq = 1;
    int inputChannels = 1;
    int outputChannels = 1;

    int kernelTime = 1;
    int kernelFreq = 1;
    int strideTime = 1;
    int strideFreq = 1;
    int dilationTime = 1;
    int dilationFreq = 1;

    // Leading samples of the full transposed output cropped away, and how many
    // samples are produced after them.
    int timeOffset = 0;
    int freqOffset = 0;
    int outputTime = 1;
    int outputFreq = 1;

    ActivationStrides input;
    ActivationStrides output;
    ActivationStrides residual;

    int residualTimeRate = 1;
    int residualFreqRate = 1;

    // SpectroStream's decoder up-sampling conv: causal in time over newFrames
    // frames plus causalTransposeHistory frames before them, 'same' in
    // frequency. Produces newFrames * st frames of freq * sf bins.
    static ConvTranspose2dShape spectroStream(int batch,
                                              int newFrames,
                                              int freq,
                                              int inputChannels,
                                              int outputChannels,
                                              int kernelTime,
                                              int kernelFreq,
                                              int strideTime,
                                              int strideFreq);
};

enum class ConvKind
{
    Forward,
    Transposed
};

// Compile-time choices: each combination is a shader of its own.
struct Conv2dOptions
{
    ConvKind kind = ConvKind::Forward;
    bool applyEluToInput = false;
    bool addResidual = false;

    // Split-K: the inner dimension is cut into splitCount ranges, each its own
    // threadgroups, and output receives the raw partial products
    // [split][batch][rows][outputChannels] — no bias, no residual, no strides —
    // for a Conv2dSplitReduce to sum. What a layer with few output positions
    // and a long inner dimension wants (a 3x3 512 -> 512 conv over 5 bins is
    // eight threadgroups walking 144 slabs each otherwise). Cannot be combined
    // with addResidual, which the reduce applies instead.
    bool splitK = false;
};

struct Conv2d final : ComputeProgram
{
    using Kind = ConvKind;
    using Options = Conv2dOptions;

    static constexpr auto tile = 64;
    static constexpr auto innerTile = 32;
    static constexpr auto threads = 256;
    static constexpr auto fragment = ComputeProgram::simdMatrixWidth;
    static constexpr auto rowFragments = 4;
    static constexpr auto columnFragments = 2;
    static constexpr auto columnSlabBase = tile * innerTile;
    static constexpr auto tileElements = tile * innerTile + innerTile * tile;

    explicit Conv2d(Options optionsToUse = {});

    void define() override;

    // Sets every uniform from the shape and dispatches. The buffers are bound
    // by the caller beforehand.
    // splits > 1 only on a kernel built with splitK; it is rounded so every
    // split is a whole number of 32-deep slabs, and clamped to the slab count.
    void dispatch(ComputePass& pass, const Conv2dShape& shape, int splits = 1);
    void dispatch(ComputePass& pass, const ConvTranspose2dShape& shape, int splits = 1);

    // The same uniforms without a dispatch, and the grid the dispatch takes:
    // what a CPU executor needs, since it dispatches by itself.
    void setShape(const Conv2dShape& shape, int splits = 1);
    void setShape(const ConvTranspose2dShape& shape, int splits = 1);

    // How many splits keep the machine busy for a layer of this many
    // threadgroups and this inner dimension: doubled while the dispatch is
    // under about a hundred groups and every split keeps four slabs or more.
    static int suggestedSplits(const Conv2dShape& shape);
    static int suggestedSplits(const ConvTranspose2dShape& shape);

    // Floats the partials buffer of a split dispatch needs:
    // splits * batch * rows * outputChannels.
    std::int64_t partialCount() const;

    struct Grid
    {
        int width = 0;
        int height = 0;
    };

    Grid grid() const { return currentGrid; }

    const Options options;

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> weight;
    Uniform<InputBuffer> bias;
    Uniform<InputBuffer> residual;
    Uniform<OutputBuffer> output;

    Uniform<UInt> rowCount;
    Uniform<UInt> innerCount;
    Uniform<UInt> inputTime;
    Uniform<UInt> inputFreq;
    Uniform<UInt> inputChannels;
    Uniform<UInt> outputFreq;
    Uniform<UInt> outputChannels;
    Uniform<UInt> kernelTime;
    Uniform<UInt> kernelFreq;
    Uniform<UInt> strideTime;
    Uniform<UInt> strideFreq;
    Uniform<UInt> dilationTime;
    Uniform<UInt> dilationFreq;
    Uniform<UInt> timeOffset;
    Uniform<UInt> freqOffset;
    Uniform<UInt> inputBatchStride;
    Uniform<UInt> inputPixelStride;
    Uniform<UInt> outputBatchStride;
    Uniform<UInt> outputPixelStride;
    Uniform<UInt> residualBatchStride;
    Uniform<UInt> residualPixelStride;
    Uniform<UInt> residualFreq;
    Uniform<UInt> residualTimeRate;
    Uniform<UInt> residualFreqRate;
    Uniform<UInt> splitCount;
    Uniform<UInt> splitLength;
    Uniform<UInt> batchCount;

    void reflectMembers(eacp::GPU::ShaderVisitor& visitor) override;

private:
    struct Geometry;

    void apply(const Geometry& geometry, int splits);
    static int suggestedSplits(int groups, int inner);

    Float stagedActivation(const UInt& inputBase,
                           const UInt& outTime,
                           const UInt& outFreq,
                           const UInt& tapTime,
                           const UInt& tapFreq,
                           const UInt& channel,
                           const Bool& inside);

    Grid currentGrid;
    std::int64_t currentPartials = 0;

    // What Conv2dSplitReduce::setFrom copies, kept host-side.
    friend struct Conv2dSplitReduce;
    struct ReduceSizes
    {
        int rows = 0, outputFreq = 0, outputChannels = 0, batch = 0, splits = 1;
        ActivationStrides output, residual;
        int residualFreq = 0, residualTimeRate = 1, residualFreqRate = 1;
    } reduceSizes;
};

// The second half of a split-K Conv2d: the partials summed in split order,
// then the bias, the residual (read as Conv2d reads it) and the store through
// the output strides — exactly Conv2d's own copy-out. setFrom(conv) takes
// every size and stride from the split kernel's last setShape(); bind
// partials, bias, residual (when built with it) and output, then
// dispatch(pass). One thread per output element.
struct Conv2dSplitReduce final : ComputeProgram
{
    explicit Conv2dSplitReduce(bool addResidualToUse = false);

    void define() override;
    void setFrom(const Conv2d& conv);
    void dispatch(ComputePass& pass);
    int elementCount() const;

    const bool addResidual;

    Uniform<InputBuffer> partials;
    Uniform<InputBuffer> bias;
    Uniform<InputBuffer> residual;
    Uniform<OutputBuffer> output;

    Uniform<UInt> rowCount;
    Uniform<UInt> outputFreq;
    Uniform<UInt> outputChannels;
    Uniform<UInt> batchCount;
    Uniform<UInt> splitCount;
    Uniform<UInt> outputBatchStride;
    Uniform<UInt> outputPixelStride;
    Uniform<UInt> residualBatchStride;
    Uniform<UInt> residualPixelStride;
    Uniform<UInt> residualFreq;
    Uniform<UInt> residualTimeRate;
    Uniform<UInt> residualFreqRate;

    void reflectMembers(eacp::GPU::ShaderVisitor& visitor) override;

private:
    int elements = 0;
};
} // namespace MRT::EDSL
