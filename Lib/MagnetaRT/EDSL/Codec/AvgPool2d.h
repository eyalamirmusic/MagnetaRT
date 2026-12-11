#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// sequence_layers' AveragePooling2D as the SpectroStream encoder's shortcuts
// use it (modeling.py:197-207): pool size = stride = (poolTime, poolFreq),
// 'semicausal' in time and 'valid' in frequency, which for a pool no larger
// than its stride is plain non-overlapping windows:
//
//   out[b, t, f, c] = (sum_{a < pt} sum_{j < pf} in[b, t*pt + a, f*pf + j, c])
//                     / (pt * pf)
//
// summed time-major, then divided (pooling.py _BaseAveragePooling._layer:
// reduce_window sum, then y_sum / d). The input is read through
// ActivationStrides-style strides (batch, pixel) from wherever the range is
// bound — a StreamTensor's fresh frames — and the output is dense
// [batch][time / pt][freq / pf][channels].
//
// One thread per output element: dispatch(pass) after setShape().
struct AvgPool2d final : ComputeProgram
{
    AvgPool2d() { compile(); }

    void define() override
    {
        auto position = threadPosition();
        auto column = position.x; // f * channels + c
        auto row = position.y;    // b * outputTime + t

        auto c = column % channels;
        auto f = column / channels;
        auto b = row / outputTime;
        auto t = row % outputTime;

        auto total = var(0.f);
        auto a = var(0u);

        loop(a.get() < poolTime,
             [&]
             {
                 auto j = var(0u);

                 loop(j.get() < poolFreq,
                      [&]
                      {
                          auto time = t * poolTime + a.get();
                          auto freq = f * poolFreq + j.get();
                          total += input[b * inputBatchStride
                                         + (time * inputFreq + freq) * inputPixelStride + c];
                          j += 1u;
                      });

                 a += 1u;
             });

        write(output,
              (row * outputFreq + f) * channels + c,
              total.get() / toFloat(poolTime * poolFreq));
    }

    void setShape(int batchToUse,
                  int inputTimeToUse,
                  int inputFreqToUse,
                  int channelsToUse,
                  int poolTimeToUse,
                  int poolFreqToUse,
                  int inputBatchStrideToUse,
                  int inputPixelStrideToUse)
    {
        batch = batchToUse;
        inputFreq = (unsigned) inputFreqToUse;
        channels = (unsigned) channelsToUse;
        poolTime = (unsigned) poolTimeToUse;
        poolFreq = (unsigned) poolFreqToUse;
        outputTime = (unsigned) (inputTimeToUse / poolTimeToUse);
        outputFreq = (unsigned) (inputFreqToUse / poolFreqToUse);
        inputBatchStride = (unsigned) inputBatchStrideToUse;
        inputPixelStride = (unsigned) inputPixelStrideToUse;
    }

    void dispatch(ComputePass& pass)
    {
        pass.dispatch(*this,
                      (int) (outputFreq.value * channels.value),
                      batch * (int) outputTime.value);
    }

    int batch = 1;

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<UInt> inputFreq;
    Uniform<UInt> channels;
    Uniform<UInt> poolTime;
    Uniform<UInt> poolFreq;
    Uniform<UInt> outputTime;
    Uniform<UInt> outputFreq;
    Uniform<UInt> inputBatchStride;
    Uniform<UInt> inputPixelStride;

    EACP_SHADER(input,
                output,
                inputFreq,
                channels,
                poolTime,
                poolFreq,
                outputTime,
                outputFreq,
                inputBatchStride,
                inputPixelStride)
};
} // namespace MRT::EDSL
