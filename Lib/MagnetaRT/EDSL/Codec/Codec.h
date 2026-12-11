#pragma once

// The SpectroStream audio decoder's kernels (Magenta RealTime's codec, mrt2):
// RVQ dequantisation, the 2D convolutions with their fused ELU, residual and
// nearest upsampling, and the inverse STFT with its overlap-add. Generic and
// parametrised; the decoder that strings them together with real weights is
// built on top of these.

#include "Conv2d.h"
#include "CopyBlocks.h"
#include "Elu.h"
#include "InverseStft.h"
#include "RvqDequantize.h"
#include "SpectroStreamDecoder.h"
#include "Upsample2d.h"
