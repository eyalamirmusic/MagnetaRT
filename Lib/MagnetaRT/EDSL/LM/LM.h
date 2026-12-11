#pragma once

// The depthformer language model's kernels (temporal + depth transformers of
// Magenta RealTime's mrt2_small): quantized projections, single-query
// attention over a windowed KV cache, the norms, the pointwise passes, the
// embedding gather and the sampler.

#include "Activations.h"
#include "Attention.h"
#include "Depthformer.h"
#include "Embedding.h"
#include "MatVec.h"
#include "Norms.h"
#include "Pointwise.h"
#include "QuantizedWeights.h"
#include "Sampler.h"
