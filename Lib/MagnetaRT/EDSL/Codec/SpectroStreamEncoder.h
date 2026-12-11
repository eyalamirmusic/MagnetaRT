#pragma once

#include "../Weights/SafeTensors.h"
#include "../KernelTypes.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace MRT::EDSL
{
// mrt2's SpectroStream encoder on the GPU: 48 kHz stereo in, 12 RVQ codes per
// 40 ms frame out — what magentart's audio prefill runs as
// spectrostream_encoder.mlxfn (the layer-mode graph) before it teacher-forces
// the codes into the LM.
//
// The layer order is spectrostream_encoder_config (modeling.py:508-714) with
// stft_spectrostream_40ms_generic_48khz_stereo_config, under the names
// Tools/Reference/export_weights.py gives the weights
// (spectrostream_encoder.safetensors):
//
//   STFT: frame t = samples [480 t, 480 t + 960) (reverse_causal: zeros past
//     the end), periodic Hann, rfft 960, the Nyquist bin dropped; channel c's
//     real and imaginary parts are group c                    [2, T, 480, 2]
//   base_conv: 7x7, 2 -> 32                                   [2, T, 480, 32]
//   encoder_k, k = 0..5, per group with shared weights:
//     conv_a(elu(conv(elu(x)))) + shortcut(x); conv 3x3 Cin -> Cin, conv_a
//     kernel max(3, 2s) at stride s, Cin -> Cout; the shortcut an average pool
//     over s (when strided), then a 1x1 when the channels change
//     strides (1,2) (1,2) (1,3) (1,2) (1,2) (2,2), channels 64 64 128 128
//     128 256                                                [2, T/2, 5, 256]
//   the groups' channels concatenated                         [T/2, 5, 512]
//   encoder_6: the same unit, stride (2,1), 512 -> 256         [T/4, 5, 256]
//   bottleneck: the same unit, stride 1, identity shortcut     [T/4, 5, 256]
//   flatten (frequency-major), then
//     conv1x1_last(x) + b2(elu(b1(elu(x)))), 1280 -> 256       [T/4, 256]
//   RVQ: per level, the nearest codebook row and the residual   [T/4, 12]
//
// Every convolution is causal in time ('semicausal': a stride-s kernel k reads
// k - s frames before its first output's frames), so the whole clip is run in
// chunks of chunkFrames codec frames (4 * chunkFrames STFT frames) with each
// conv's input history carried from one chunk to the next on the GPU — the
// same arithmetic as the layer graph over the whole clip at a fraction of its
// activation memory. One encode() records every chunk and the RVQ into one
// command buffer and waits for it once.
class SpectroStreamEncoder
{
public:
    static constexpr auto levelCount = 12;
    static constexpr auto samplesPerFrame = 1920;
    static constexpr auto audioChannels = 2;
    static constexpr auto embeddingSize = 256;

    // Codec frames a chunk encodes (100 STFT frames): about 90 MB of
    // activations, buffers allocated once.
    static constexpr auto defaultChunkFrames = 25;

    // Binds the weights out of the file (zero-copy where the device allows)
    // and builds every kernel and buffer on `device`; used only on the thread
    // that owns it. Throws SafeTensorsError when a tensor is missing or has the
    // wrong shape. The file must outlive this.
    SpectroStreamEncoder(const SafeTensorsFile& weights,
                         eacp::GPU::Device& device,
                         int chunkFrames = defaultChunkFrames);
    explicit SpectroStreamEncoder(const SafeTensorsFile& weights,
                                  int chunkFrames = defaultChunkFrames);
    ~SpectroStreamEncoder();

    // The first `frames` codec frames of interleaved stereo at 48 kHz:
    // frames * 12 codes, frame-major, each in [0, 1024). Samples past
    // frames * 1920 are read only as the last STFT frame's lookahead (zeros
    // where there are none), which is how magentart's zero-padded 28 s input
    // ends a clip. Starts from silence every call.
    std::vector<std::int32_t> encode(std::span<const float> interleavedStereo, int frames);

    // All the whole frames of the clip.
    std::vector<std::int32_t> encode(std::span<const float> interleavedStereo);

    // The last encode()'s embeddings, [frames][256].
    Vector<float> readEmbeddings() const;

    // What the last chunk of the last encode() produced at a point of the
    // network (that chunk's own frames only), dense, for checking against
    // Tools/Reference's encoder_reference.safetensors taps:
    //   Stft        [2, T, 480, 2]
    //   BaseConv    [2, T, 480, 32]
    //   Encoder0..4 [2, T, F_k, C_k]
    //   Encoder5    [2, T/2, 5, 256]   (the groups, de-interleaved)
    //   Encoder6    [T/4, 5, 256]
    //   Bottleneck  [T/4, 5, 256]
    // with T = 4 * chunkFrames.
    enum class Tap
    {
        Stft,
        BaseConv,
        Encoder0,
        Encoder1,
        Encoder2,
        Encoder3,
        Encoder4,
        Encoder5,
        Encoder6,
        Bottleneck
    };

    Vector<float> read(Tap tap) const;

    int getChunkFrames() const;

    // The GPU's timings of the last encode().
    const eacp::GPU::FrameTimings& lastTimings() const;

private:
    struct State;
    std::unique_ptr<State> state;
};

// The [2 * bins][2][1][frameStep] weight the STFT runs as: a Conv2d over the
// audio cut into frameStep-sample blocks (one block a time step, the block's
// samples its channels), two blocks a frame. Output channel 2k is bin k's real
// part and 2k + 1 its imaginary part, as rfft gives them:
//
//   w[2k,     a, 0, s] =  window[m] * cos(2 pi k m / fftLength)
//   w[2k + 1, a, 0, s] = -window[m] * sin(2 pi k m / fftLength),  m = a * step + s
//
// Computed in double, rounded once. frameLength = fftLength = 2 * frameStep.
Vector<float> stftBasis(int fftLength, int bins, const Vector<float>& window);
} // namespace MRT::EDSL
