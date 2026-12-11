#pragma once

#include "Conv2d.h"
#include "CopyBlocks.h"
#include "InverseStft.h"
#include "RvqDequantize.h"

#include "../Weights/SafeTensors.h"

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace MRT::EDSL
{
// mrt2's SpectroStream decoder, streaming, on the GPU: 12 RVQ codes for one
// token frame in, 1920 stereo samples (40 ms at 48 kHz) out.
//
// The layer order is spectrostream_decoder_config (modeling.py:717-918) with
// stft_spectrostream_40ms_generic_48khz_stereo_config (modeling.py:1309-1357),
// under the names Tools/Reference/README.md gives the exported weights:
//
//   RVQ: sum of 12 codebook rows                                  [1, 1, 256]
//   input:  first(x) + b2(elu(b1(x))), 1x1 256 -> 2560, viewed as  [1, 5, 512]
//   input_unit: x + conv(elu(conv_a(elu(x)))), 3x3 512             [1, 5, 512]
//   decoder_k, k = 0..6:
//     shortcut(x) (1x1, levels 0, 1, 4, 6; else x), nearest-upsampled by s
//     + conv(elu(convT(elu(x))))   convT kernel max(3, 2s), stride s; conv 3x3
//     level 0 runs at batch 1 with 1024 channels; from level 1 on, the two
//     512-channel halves are two groups on the batch axis with shared weights
//   output: conv 7x7 (elu(x)), 64 -> 2 per group, the groups concatenated
//                                                                 [4, 480, 4]
//   Lookahead(4): the first 4 STFT frames after reset() are invalid, so the
//     first call's audio is zeros (its frames never reach the overlap-add)
//   inverse STFT: 480 bins + a zero Nyquist, irfft 960, synthesis window,
//     causal overlap-add at 480                                   [1920, 2]
//
// Streaming state lives on the GPU: every conv with a time kernel reads its
// input together with the frames before it (Conv2d's 'valid in time' contract)
// out of a pair of buffers [batch][history + new][freq][channel] that swap
// each call, the history carried from one to the other by CopyBlocks at the
// end of the call; the overlap-add tail is a pair the same way. One call
// records the whole frame into one command buffer — one serial compute pass —
// and waits for it once.
class SpectroStreamDecoder
{
public:
    static constexpr auto levelCount = 12;
    static constexpr auto samplesPerFrame = 1920;
    static constexpr auto audioChannels = 2;

    // Builds every kernel and buffer and binds the weights out of the file
    // (zero-copy where the device allows). Throws SafeTensorsError when a
    // tensor is missing or has the wrong shape. The file must outlive this.
    explicit SpectroStreamDecoder(const SafeTensorsFile& weights);

    // The same on a Device of the caller's: every buffer, pipeline and command
    // buffer belongs to it, so the decoder is used (and destroyed) only on the
    // thread that owns that Device. What a worker thread with its own Device,
    // like EDSLEngine's inference thread, constructs.
    SpectroStreamDecoder(const SafeTensorsFile& weights, eacp::GPU::Device& device);
    ~SpectroStreamDecoder();

    // Back to the start of a stream: zero history, zero overlap-add tail, the
    // lookahead armed again.
    void reset();

    // One token frame: codes for levels 0..11 (each in [0, 1024)), audio
    // written as 1920 interleaved stereo frames (3840 floats).
    void decode(std::span<const std::int32_t> codes, std::span<float> audio);

    // The f32 -> int16 conversion Magenta RT ends with:
    // round(32767.5 * clip(0.5 * x, -1, 1) - 0.5), rounding half to even.
    static void toInt16(std::span<const float> audio, std::span<std::int16_t> pcm);

    // When on, every layer is its own labelled pass, so lastTimings() breaks
    // the frame down layer by layer (and costs a little more).
    void setPerLayerPasses(bool shouldSplit);

    // Split-K for the layers with few output positions (on by default):
    // Conv2d::suggestedSplits decides each layer's split count. Off runs every
    // conv as one dispatch; for comparisons.
    void setSplitK(bool shouldSplit);

    // The output stage, fused into the final overlap-add kernel (no extra
    // pass): audio = clamp(gain * x, -limit, limit). By default (gain 1, no
    // limit) the audio is the codec's own f32, the level of the reference's
    // codec.audio_f32 — twice what plays: the shipped graph emits
    // int16 = round(32767.5 * clip(0.5 * x) - 0.5) and magentart plays it as
    // int16 / 32768, i.e. clip(0.5 * x). A player passes playbackGain and
    // playbackLimit to sound like Magenta. With quantizeToInt16, every sample
    // is instead exactly the graph's int16 / 32768 (gain and limit implied),
    // for bit-level parity checks.
    static constexpr float playbackGain = 0.5f;
    static constexpr float playbackLimit = 1.f;
    void setOutputStage(float gain, bool quantizeToInt16 = false, float limit = 3.0e38f);

    // The GPU's timings of the last decode(): one pass, or one per layer.
    const eacp::GPU::FrameTimings& lastTimings() const;

    // What the last decode() produced at a point of the network, dense, for
    // checking against a reference:
    //   Rvq         [256]
    //   Input       [2560]              (= [5, 512])
    //   InputUnit   [5, 512]
    //   Decoder0    [2, 5, 1024]
    //   Decoder1..6 [2 groups, 4, F, C]
    //   Output      [4, 480, 4]         (the groups concatenated)
    //   Audio       [1920, 2]
    enum class Tap
    {
        Rvq,
        Input,
        InputUnit,
        Decoder0,
        Decoder1,
        Decoder2,
        Decoder3,
        Decoder4,
        Decoder5,
        Decoder6,
        Output,
        Audio
    };

    Vector<float> read(Tap tap) const;

private:
    struct State;
    std::unique_ptr<State> state;
};
} // namespace MRT::EDSL
