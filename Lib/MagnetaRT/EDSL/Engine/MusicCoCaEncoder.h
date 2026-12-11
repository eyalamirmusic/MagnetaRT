#pragma once

#include "FrameTokenSource.h"

#include <memory>
#include <string>

namespace MRT::EDSL
{
inline constexpr auto musicCoCaEmbeddingDimension = 768;

// MusicCoCa's text tower: a prompt in, the 12 style tokens out. A mirror of
// magentart's MLXEngine path for one text prompt at full weight
// (mlx_engine.cpp encode_single_prompt, apply_mapper, quantize_embedding):
//
//   1. lowercase; SentencePiece ids with BOS (1) in front; padded to 128 with
//      id 0 / padding 1.0, truncated past 128
//   2. text_encoder.tflite -> a 768-d embedding
//   3. mapper.tflite (embedding, numpy RandomState(0).randn(768) noise) and
//      L2-normalize — or, with no mapper, L2-normalize the raw embedding
//   4. L2-normalize again (the quantizer input) and
//      pretrained_vector_quantizer.tflite -> 12 int32 tokens
//
// TFLite's C API on the CPU, XNNPACK with one thread, as magentart runs it.
// Built where the tensorflow-lite and sentencepiece targets are (for now, the
// ones magenta-realtime fetches); isAvailable() says whether this build has
// it, and elsewhere every instance is invalid with a reason.
//
// Not thread-safe and slow (tens of ms): construct, use and destroy one on a
// worker thread of its own, never the audio or the inference thread.
class MusicCoCaEncoder
{
public:
    // Whether this build has the encoder at all.
    static bool isAvailable();

    // Loads <resources>/musiccoca/{spm.model, text_encoder.tflite,
    // pretrained_vector_quantizer.tflite} and, if there, mapper.tflite.
    explicit MusicCoCaEncoder(const std::string& resourcesDirectory);
    ~MusicCoCaEncoder();

    MusicCoCaEncoder(const MusicCoCaEncoder&) = delete;
    MusicCoCaEncoder& operator=(const MusicCoCaEncoder&) = delete;

    bool isValid() const;
    const std::string& error() const;
    bool hasMapper() const;

    // Whether audio_preprocessor.tflite and music_encoder.tflite loaded too
    // (optional: without them only text prompts encode).
    bool hasAudioEncoder() const;

    // Steps 1-3: the prompt's normalized embedding.
    bool embed(const std::string& text, float* embedding);

    // Step 4 alone, for a blend of embeddings: L2-normalize a copy and
    // quantize it (mlx_engine.cpp quantize_embedding).
    bool quantize(const float* embedding, StyleTokens& tokens);

    // MusicCoCa's audio tower (mlx_engine.cpp encode_audio_prompt): up to
    // 10 s of 16 kHz mono, zero-padded or cut to the preprocessor's input,
    // through audio_preprocessor.tflite and music_encoder.tflite, then
    // L2-normalized.
    bool embedAudio(const float* samples, int count, float* embedding);

    // All four steps. False (and error() says why) when the encoder is invalid
    // or a model fails to run.
    bool encode(const std::string& text, StyleTokens& tokens);

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

// numpy's legacy np.random.RandomState(seed).randn: MT19937 with numpy's
// scalar seeding and the polar Box-Muller of legacy_gauss, so the mapper's
// noise is exactly the Python reference's (and magentart's).
class NumpyRandomState
{
public:
    explicit NumpyRandomState(std::uint32_t seed);

    void randn(float* out, int count);
    double nextGauss();

private:
    std::uint32_t nextUInt32();
    double nextDouble();
    void generate();

    static constexpr int stateSize = 624;
    std::uint32_t key[stateSize];
    int position = stateSize;
    bool hasGauss = false;
    double gauss = 0.0;
};
} // namespace MRT::EDSL
