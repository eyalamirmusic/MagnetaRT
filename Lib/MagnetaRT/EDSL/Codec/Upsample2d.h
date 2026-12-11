#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// sequence_layers' Upsample2D (mlx/_src/simple.py, Upsample2D.layer): nearest
// neighbour, mx.repeat along time by timeRate and then along frequency by
// freqRate, over dense channels-last [batch][time][freq][channel]:
//
//   out[b, t, f, c] = in[b, t / timeRate, f / freqRate, c]
//
// It is stateless, so streaming changes nothing. The decoder's residual
// shortcut needs it only as an addend, which Conv2d reads through directly
// (Conv2dShape::residualTimeRate / residualFreqRate); this is the standalone
// form. One thread per output element: dispatch(pass, ...).
struct Upsample2d final : ComputeProgram
{
    Upsample2d() { compile(); }

    void define() override
    {
        auto i = threadId();
        auto channel = i % channels;
        auto position = i / channels;
        auto freq = position % outputFreq;
        auto frames = position / outputFreq;
        auto time = frames % outputTime;
        auto batch = frames / outputTime;
        auto inputTime = outputTime / timeRate;
        auto inputFreq = outputFreq / freqRate;

        auto at = ((batch * inputTime + time / timeRate) * inputFreq + freq / freqRate)
                      * channels
                  + channel;

        write(output, i, input[at]);
    }

    void dispatch(ComputePass& pass,
                  int batch,
                  int inputTime,
                  int inputFreq,
                  int channelCount,
                  int timeRateToUse,
                  int freqRateToUse)
    {
        setShape(inputTime, inputFreq, channelCount, timeRateToUse, freqRateToUse);
        pass.dispatch(*this, outputCount(batch));
    }

    void setShape(int inputTime,
                  int inputFreq,
                  int channelCount,
                  int timeRateToUse,
                  int freqRateToUse)
    {
        outputTime = (unsigned) (inputTime * timeRateToUse);
        outputFreq = (unsigned) (inputFreq * freqRateToUse);
        channels = (unsigned) channelCount;
        timeRate = (unsigned) timeRateToUse;
        freqRate = (unsigned) freqRateToUse;
    }

    int outputCount(int batch) const
    {
        return batch * (int) outputTime.value * (int) outputFreq.value
               * (int) channels.value;
    }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<UInt> outputTime;
    Uniform<UInt> outputFreq;
    Uniform<UInt> channels;
    Uniform<UInt> timeRate;
    Uniform<UInt> freqRate;

    EACP_SHADER(input, output, outputTime, outputFreq, channels, timeRate, freqRate)
};
} // namespace MRT::EDSL
