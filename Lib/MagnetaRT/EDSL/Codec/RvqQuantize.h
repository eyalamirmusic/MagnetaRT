#pragma once

#include "../KernelTypes.h"

namespace MRT::EDSL
{
// One level of ResidualVectorQuantizer.embeddings_to_codes (spectrostream/
// modeling.py), the nearest codebook row by squared distance written the way
// modeling.py writes it, then the residual for the next level:
//
//   d[j]   = (sum_d r[d]^2 - 2 * dots[j]) + norms[j]
//   code   = argmin_j d[j]                     (the first of equal minima)
//   r'[d]  = r[d] - codebook[code, d]
//
// dots[t, j] = r[t] . codebook[j] is the product the caller computes for the
// whole level beforehand (a pointwise Conv2d of the residual against the
// level's [codebookSize][dimension] codebook, which is its weight layout), and
// norms[j] = |codebook[j]|^2 (modeling.py's precompute_codebook_norms).
//
// Layouts:
//   residualIn / residualOut  float [frames][dimension] (different buffers)
//   dots                      float [frames][codebookSize]
//   codebook                  float [codebookSize][dimension], this level's
//   norms                     float [codebookSize], this level's
//   codes                     uint  [frames][codeStride], column `level` written
//
// One thread per frame, walking the codebook serially: dispatch(pass, frames).
struct RvqQuantize final : ComputeProgram
{
    RvqQuantize() { compile(); }

    void define() override
    {
        auto frame = threadId();

        auto squared = var(0.f);
        auto d = var(0u);

        loop(d.get() < dimension,
             [&]
             {
                 auto value = residualIn[frame * dimension + d.get()];
                 squared += value * value;
                 d += 1u;
             });

        auto best = var(0u);
        auto bestDistance = var(0.f);
        auto j = var(0u);

        loop(j.get() < codebookSize,
             [&]
             {
                 auto twice = 2.f * dots[frame * codebookSize + j.get()];
                 auto distance = (squared.get() - twice) + norms[j.get()];

                 ifThen(j.get() == 0u || distance < bestDistance.get(),
                        [&]
                        {
                            best = j.get();
                            bestDistance = distance;
                        });

                 j += 1u;
             });

        write(codes, frame * codeStride + level, best.get());

        auto e = var(0u);

        loop(e.get() < dimension,
             [&]
             {
                 auto at = frame * dimension + e.get();
                 write(residualOut,
                       at,
                       residualIn[at] - codebook[best.get() * dimension + e.get()]);
                 e += 1u;
             });
    }

    void setShape(int dimensionToUse, int codebookSizeToUse, int codeStrideToUse, int levelToUse)
    {
        dimension = (unsigned) dimensionToUse;
        codebookSize = (unsigned) codebookSizeToUse;
        codeStride = (unsigned) codeStrideToUse;
        level = (unsigned) levelToUse;
    }

    void dispatch(ComputePass& pass, int frames) { pass.dispatch(*this, frames); }

    Uniform<InputBuffer> residualIn;
    Uniform<InputBuffer> dots;
    Uniform<InputBuffer> codebook;
    Uniform<InputBuffer> norms;
    Uniform<OutputBuffer> residualOut;
    Uniform<UIntOutputBuffer> codes;
    Uniform<UInt> dimension;
    Uniform<UInt> codebookSize;
    Uniform<UInt> codeStride;
    Uniform<UInt> level;

    EACP_SHADER(residualIn,
                dots,
                codebook,
                norms,
                residualOut,
                codes,
                dimension,
                codebookSize,
                codeStride,
                level)
};
} // namespace MRT::EDSL
