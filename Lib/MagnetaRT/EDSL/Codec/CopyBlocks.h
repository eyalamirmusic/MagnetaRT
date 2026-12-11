#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// blockCount blocks of blockLength floats, each read from input at
// b * inputStride and written to output at b * outputStride:
//
//   output[b * outputStride + i] = input[b * inputStride + i]
//
// What a streaming conv's history is carried with: the last frames of this
// call's [batch][history + new][freq][channel] input are one block per batch,
// copied to the front of the other buffer of the pair, which the next call
// writes its new frames behind. Bind ranges to start the blocks at an offset.
// input and output must be different buffers. dispatch(pass, ...).
struct CopyBlocks final : ComputeProgram
{
    CopyBlocks() { compile(); }

    void define() override
    {
        auto position = threadPosition();
        auto i = position.x;
        auto block = position.y;

        write(output, block * outputStride + i, input[block * inputStride + i]);
    }

    void setShape(int inputStrideToUse, int outputStrideToUse)
    {
        inputStride = (unsigned) inputStrideToUse;
        outputStride = (unsigned) outputStrideToUse;
    }

    void dispatch(ComputePass& pass,
                  int blockLength,
                  int blockCount,
                  int inputStrideToUse,
                  int outputStrideToUse)
    {
        setShape(inputStrideToUse, outputStrideToUse);
        pass.dispatch(*this, blockLength, blockCount);
    }

    Uniform<InputBuffer> input;
    Uniform<OutputBuffer> output;
    Uniform<UInt> inputStride;
    Uniform<UInt> outputStride;

    EACP_SHADER(input, output, inputStride, outputStride)
};
} // namespace MRT::EDSL
