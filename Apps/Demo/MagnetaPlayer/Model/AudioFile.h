#pragma once

#include <string>
#include <vector>

namespace MagnetaPlayer
{
// An audio file decoded and converted for the engine: interleaved float at
// the asked-for rate and channel count, at most `maxFrames` frames (the rest
// of the file is not read). Empty `samples` and an `error` when the file
// could not be read.
struct DecodedAudio
{
    std::vector<float> samples;
    int frames = 0;
    int channels = 0;
    std::string error;

    bool ok() const { return frames > 0; }
};

// miniaudio's decoder: WAV, FLAC and MP3. Multichannel input is averaged down
// to mono, as upstream does (Waveform.as_mono("average")). Blocking: call it
// off the UI thread.
DecodedAudio decodeAudioFile(const std::string& path,
                             int sampleRate,
                             int channels,
                             int maxFrames);

// What an audio prompt is: the file at 16 kHz mono, up to 10 s
// (MRT::audioPromptMaxSamples); the engine loops a shorter clip to fill them.
DecodedAudio decodeAudioPrompt(const std::string& path);

// What audio prefill takes: 48 kHz interleaved stereo, up to 28 s
// (MRT::prefillMaxSamples frames).
DecodedAudio decodePrefillAudio(const std::string& path);

// The extensions the decoder reads, for a file chooser's filter.
std::vector<std::string> getReadableAudioExtensions();

// "loop.wav" for "/a/b/loop.wav".
std::string fileNameOf(const std::string& path);
} // namespace MagnetaPlayer
