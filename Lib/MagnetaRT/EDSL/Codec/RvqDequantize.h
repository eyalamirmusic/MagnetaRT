#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// ResidualVectorQuantizer.codes_to_embeddings (spectrostream/modeling.py,
// use_gather=True): the embedding of a frame is the sum, over the first
// levelCount quantizer levels, of the code's row of that level's codebook.
//
//   out[t, d] = sum_{l < levelCount} table[l, codes[t, l] mod codebookSize, d]
//
// summed left to right from level 0, the order modeling.py keeps so the result
// is bit-identical to one gather per level. The mod is use_unique_codes'
// (codes offset by l * codebookSize); on plain codes it changes nothing.
//
// Layouts:
//   codes   uint32 [frames][codeStride], the first levelCount of each row used
//           (codes are non-negative; an int32 buffer of them is the same bytes)
//   table   float  [levels][codebookSize][dimension] — mrt2's [64][1024][256]
//   output  float  [frames][dimension]
//
// One thread per output element over a 2D grid: dispatch(pass, frames), the
// grid being (dimension, frames).
struct RvqDequantize final : ComputeProgram
{
    RvqDequantize() { compile(); }

    void define() override
    {
        auto position = threadPosition();
        auto element = position.x;
        auto frame = position.y;

        auto total = var(0.f);
        auto level = var(0u);

        loop(level.get() < levelCount,
             [&]
             {
                 auto code = codes[frame * codeStride + level.get()] % codebookSize;
                 total += table[(level.get() * codebookSize + code) * dimension + element];
                 level += 1u;
             });

        write(output, frame * dimension + element, total.get());
    }

    void setShape(int levels, int codeStrideToUse, int codebookSizeToUse, int dimensionToUse)
    {
        levelCount = (unsigned) levels;
        codeStride = (unsigned) codeStrideToUse;
        codebookSize = (unsigned) codebookSizeToUse;
        dimension = (unsigned) dimensionToUse;
    }

    void dispatch(ComputePass& pass, int frames)
    {
        pass.dispatch(*this, (int) dimension.value, frames);
    }

    Uniform<UIntInputBuffer> codes;
    Uniform<InputBuffer> table;
    Uniform<OutputBuffer> output;
    Uniform<UInt> levelCount;
    Uniform<UInt> codeStride;
    Uniform<UInt> codebookSize;
    Uniform<UInt> dimension;

    EACP_SHADER(codes, table, output, levelCount, codeStride, codebookSize, dimension)
};
} // namespace MRT::EDSL
