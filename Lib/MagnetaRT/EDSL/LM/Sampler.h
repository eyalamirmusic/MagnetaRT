#pragma once

#include "../Reduce.h"

namespace MRT::EDSL
{
// One token per row of logits, picked on the GPU so the id can feed the next
// embedding gather without a round trip. depthformer.py's
// _sample_categorical_with_temperature with a logits window:
//
//   kth   = the topK-th largest logit (ties counted, as sort + take does)
//   kept  = logit >= kth ? logit : -0.7 * FLT_MAX      (topK 0: keep all)
//   token = argmax(kept + temperature * noise) + idOffset
//
// Mode::Gumbel takes the Gumbel noise as an input buffer of the same layout
// as the logits — drawn on the host, so the random stream stays the
// reference's (MLX draws it at full vocabulary width and slices the window;
// the host does the same and uploads the window). Mode::Greedy is the plain
// argmax, no noise and no top-k. argmax ties go to the lowest index, as
// mx.argmax does.
//
// The k-th largest is found by a radix select over the logits' order-
// preserving bit patterns: 32 / radixBits rounds, each a count over the
// logits and a fold per candidate digit, building the largest threshold t
// with count(key >= t) >= topK — exactly the k-th largest key, duplicates
// included. Independent of k, no sort. Each lane holds its logits' keys in
// registers (maxLogits / lanes of them, element lane + lanes * e), so a round
// touches no memory. The cost is instruction issue on the one core a group
// runs on: measured on an M4 Max over 1024 logits, 64 or 128 lanes at one bit
// per round is fastest (~12.5 us); 32 lanes (SIMD folds, but twice the
// compares per lane) ~15.5 us, 256 ~18 us, wider radix digits slower.
//
// logits / noise are [rows, logitCount] contiguous, logitCount at most
// maxLogits; tokens is a UInt buffer [rows]. One group per row:
// dispatchRows(pass, rows).
struct Sampler final : ReducingProgram
{
    enum class Mode
    {
        Gumbel,
        Greedy
    };

    struct Options
    {
        Mode mode = Mode::Gumbel;
        int lanes = 64;
        int maxLogits = 1024;
        // Bits of the threshold settled per radix round: 1, 2, 4 or 8.
        int radixBits = 1;
    };

    // sequence_layers' get_large_negative_number: -0.7 * float max.
    static constexpr auto maskedLogit = -0.7f * 3.4028234663852886e38f;

    Sampler();
    explicit Sampler(Options optionsToUse);

    void define() override;

    const Options options;

    Uniform<InputBuffer> logits;
    Uniform<InputBuffer> noise;
    Uniform<UIntOutputBuffer> tokens;
    // Forced outputs, indexed like tokens: a value other than noForcedToken
    // is stored as the row's token in place of the sample (the
    // depthformer's forced_output; ids in the same space as the samples,
    // i.e. including idOffset).
    Uniform<UIntInputBuffer> forced;

    Uniform<UInt> logitCount;
    Uniform<UInt> topK;
    Uniform<UInt> idOffset;
    Uniform<Float> temperature;
    // Row r's token is stored at tokens[tokenIndex + r].
    Uniform<UInt> tokenIndex;
    // Nonzero: read forced (which must then be bound).
    Uniform<UInt> forcing;

    static constexpr auto noForcedToken = 0xffffffffu;

    EACP_SHADER(logits,
                noise,
                tokens,
                forced,
                logitCount,
                topK,
                idOffset,
                temperature,
                tokenIndex,
                forcing)
};
} // namespace MRT::EDSL
