#include "AudioFile.h"

#include <MagnetaRT/Engine/Parameters.h>

#include <miniaudio.h>

#include <filesystem>

namespace MagnetaPlayer
{
DecodedAudio decodeAudioFile(const std::string& path,
                             int sampleRate,
                             int channels,
                             int maxFrames)
{
    auto result = DecodedAudio {};

    auto config = ma_decoder_config_init(ma_format_f32,
                                         (ma_uint32) channels,
                                         (ma_uint32) sampleRate);
    config.channelMixMode = ma_channel_mix_mode_rectangular;

    auto decoder = ma_decoder {};

    if (ma_decoder_init_file(path.c_str(), &config, &decoder) != MA_SUCCESS)
    {
        result.error = "could not read " + fileNameOf(path)
                       + " (WAV, FLAC and MP3 are supported)";
        return result;
    }

    result.channels = channels;
    result.samples.assign((size_t) maxFrames * (size_t) channels, 0.f);

    auto framesRead = ma_uint64 {0};
    const auto status = ma_decoder_read_pcm_frames(
        &decoder, result.samples.data(), (ma_uint64) maxFrames, &framesRead);

    ma_decoder_uninit(&decoder);

    if ((status != MA_SUCCESS && status != MA_AT_END) || framesRead == 0)
    {
        result.samples.clear();
        result.error = fileNameOf(path) + " holds no audio";
        return result;
    }

    result.frames = (int) framesRead;
    result.samples.resize((size_t) result.frames * (size_t) channels);
    return result;
}

DecodedAudio decodeAudioPrompt(const std::string& path)
{
    return decodeAudioFile(
        path, MRT::audioPromptSampleRate, 1, MRT::audioPromptMaxSamples);
}

DecodedAudio decodePrefillAudio(const std::string& path)
{
    return decodeAudioFile(
        path, MRT::engineSampleRate, MRT::engineChannels, MRT::prefillMaxSamples);
}

std::vector<std::string> getReadableAudioExtensions()
{
    return {"wav", "flac", "mp3"};
}

std::string fileNameOf(const std::string& path)
{
    return std::filesystem::path(path).filename().string();
}
} // namespace MagnetaPlayer
