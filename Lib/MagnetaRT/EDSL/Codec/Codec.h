#pragma once

// The SpectroStream codec's kernels (Magenta RealTime's codec, mrt2): RVQ
// quantisation and dequantisation, the 2D convolutions with their fused ELU,
// residual and nearest upsampling, average pooling, and the inverse STFT with
// its overlap-add. Generic and parametrised; the decoder and the encoder that
// string them together with real weights are built on top of these.

#include "AvgPool2d.h"
#include "Conv2d.h"
#include "CopyBlocks.h"
#include "Elu.h"
#include "InverseStft.h"
#include "RvqDequantize.h"
#include "RvqQuantize.h"
#include "SpectroStreamDecoder.h"
#include "SpectroStreamEncoder.h"
#include "Upsample2d.h"
