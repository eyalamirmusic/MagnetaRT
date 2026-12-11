#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// SpectroStream's inverse STFT (spectrostream_inverse_stft_config,
// modeling.py:314-370, over sequence_layers' InverseSTFT in mlx/_src/dsp.py):
// the decoder's [time][bins][2 * audioChannels] output read as complex bins
// (channel 2c the real part and 2c + 1 the imaginary part of audio channel c,
// mx.view(complex64) over the float pairs), the Nyquist bin padded with zero
// (keep_dc=True), irfft of fftLength, the synthesis window applied, and a
// causal overlap-add at frameStep. For mrt2: 480 bins, fftLength = frameLength
// = 960, frameStep 480, so each decoder frame becomes 480 samples a channel and
// a token frame (4 decoder frames) 1920.
//
// Two kernels, dispatched one after the other in the same pass:
//
// InverseStftFrames — the windowed irfft of every (frame, channel) as one
// product against a basis matrix built once on the host (inverseStftBasis),
// the way Whisper's mel front end does its DFT:
//
//   frames[t, c, n] = sum_{k, part} in[t, k, 2c + part] * basis[2k + part, n]
//
// with the irfft's 1/N, its doubling of the interior bins, the window, and
// irfft's disregard of the imaginary part of DC (and of Nyquist, were it
// present) all folded into the basis. Layouts:
//   input   [frames][binCount][inputPixelStride], channel 2c + part at offset
//           2c + part of each bin (inputPixelStride = 2 * channels dense)
//   basis   [2 * binCount][frameLength]
//   frames  [frames][channels][frameLength]
// One thread per (sample n, block of rowsPerThread (frame, channel) rows), so
// the basis is read once per row block: dispatch(pass, frameCount).
//
// OverlapAdd — sequence_layers' causal OverlapAdd step: the frames laid at
// frameStep and summed, plus the tail the previous call left, with the new
// tail handed on:
//
//   p in [0, T*H + L - H):  sum = stateIn[p] (p < L - H)
//                               + sum over q of frames[q, c, p - q*H]
//                           p <  T*H  -> output[p][c]
//                           p >= T*H  -> stateOut[p - T*H][c]
//
// The state is two buffers the caller ping-pongs (stateIn is read while
// stateOut is written, by other threads of the same dispatch), each
// [frameLength - frameStep][channels], zero at the start of a stream. Output
// is [T * frameStep][channels], interleaved.
struct InverseStftFrames final : ComputeProgram
{
    static constexpr auto rowsPerThread = 8;

    InverseStftFrames() { compile(); }

    void define() override;

    void setShape(int binCountToUse,
                  int channelCount,
                  int frameLengthToUse,
                  int inputPixelStrideToUse = 0);

    void dispatch(ComputePass& pass, int frameCount);

    struct Grid
    {
        int width = 0;
        int height = 0;
    };

    Grid gridFor(int frameCount) const;

    Uniform<InputBuffer> input;
    Uniform<InputBuffer> basis;
    Uniform<OutputBuffer> frames;
    Uniform<UInt> rowCount;
    Uniform<UInt> binCount;
    Uniform<UInt> channels;
    Uniform<UInt> frameLength;
    Uniform<UInt> inputPixelStride;

    EACP_SHADER(input, basis, frames, rowCount, binCount, channels, frameLength, inputPixelStride)
};

struct OverlapAdd final : ComputeProgram
{
    OverlapAdd()
    {
        outputGain = 1.f;
        outputLimit = noLimit;
        quantizeToInt16 = 0u;
        compile();
    }

    static constexpr float noLimit = 3.0e38f;

    void define() override;

    void setShape(int frameCountToUse, int channelCount, int frameLengthToUse, int frameStepToUse);

    // The output stage, applied to `output` only (the carried state stays the
    // plain overlap-add sum): output = clamp(sum * gain, -limit, limit), and
    // with quantize set, snapped to what the shipped graph's int16 output
    // becomes when played as int16 / 32768 —
    // round_half_even(32767.5 * clip(0.5 * sum, -1, 1) - 0.5) / 32768 —
    // which already contains the graph's 0.5 and clip, so gain and limit are
    // ignored then.
    void setOutputStage(float gain, bool quantize, float limit = noLimit)
    {
        outputGain = gain;
        outputLimit = limit;
        quantizeToInt16 = quantize ? 1u : 0u;
    }

    void dispatch(ComputePass& pass);

    struct Grid
    {
        int width = 0;
        int height = 0;
    };

    Grid grid() const;

    Uniform<InputBuffer> frames;
    Uniform<InputBuffer> stateIn;
    Uniform<OutputBuffer> output;
    Uniform<OutputBuffer> stateOut;
    Uniform<UInt> frameCount;
    Uniform<UInt> channels;
    Uniform<UInt> frameLength;
    Uniform<UInt> frameStep;
    Uniform<Float> outputGain;
    Uniform<Float> outputLimit;
    Uniform<UInt> quantizeToInt16;

    EACP_SHADER(frames,
                stateIn,
                output,
                stateOut,
                frameCount,
                channels,
                frameLength,
                frameStep,
                outputGain,
                outputLimit,
                quantizeToInt16)
};

// sequence_layers' signal.hann_window (periodic by default), computed in
// double and rounded once.
Vector<float> hannWindow(int length, bool periodic = true);

// signal.inverse_stft_window_fn(frameStep, hann_window)(frameLength): the
// forward window divided by the sum of its squares over the frames that
// overlap each sample, zero where that sum is zero (mlx/signal.py:103-131).
Vector<float> inverseStftWindow(int frameLength, int frameStep);

// The [2 * binCount][frameLength] basis InverseStftFrames multiplies by. Row
// 2k + 0 is the real part of bin firstBin + k, row 2k + 1 its imaginary part:
//
//   basis[2k, n]     =  w[n] * g_k * cos(2 pi (firstBin + k) n / N) / N
//   basis[2k + 1, n] = -w[n] * g_k * sin(2 pi (firstBin + k) n / N) / N
//
// with N = fftLength, g = 1 at DC and Nyquist and 2 between, and the imaginary
// rows of DC and Nyquist zero, which is numpy's / MLX's irfft. Samples at or
// past fftLength (a frame longer than the FFT, fft_padding 'right') are zero,
// and a frame shorter than the FFT keeps its first frameLength samples.
// keep_dc=True is firstBin 0; keep_dc=False would be firstBin 1. Computed in
// double. window is frameLength long.
Vector<float> inverseStftBasis(int fftLength,
                               int frameLength,
                               int binCount,
                               int firstBin,
                               const Vector<float>& window);
} // namespace MRT::EDSL
