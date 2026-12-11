#include <MagnetaRT/MagnetaRT.h>

#include <MakeASound/Files/MakeASoundFiles.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

// A text prompt in, a 48 kHz stereo WAV out, with no audio device involved.
//
// Loads a model through createDefaultEngine(), starts it, and pulls render()
// in blocks at the pace an audio callback would — so what it measures is
// whether generation keeps up with real time — then writes what it got. It is
// the headless check that a model on disk actually makes music.

namespace MagnetaRender
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr auto usage =
    "usage: MagnetaRender [--model <path>] [--resources <dir>] [--prompt <text>]\n"
    "                     [--seconds <n>] [--output <file.wav>] [--block <n>]\n"
    "                     [--temperature <t>] [--topk <k>] [--guidance <g>]\n"
    "                     [--note-guidance <g>] [--drum-guidance <g>]\n"
    "                     [--prefill-silence] [--prefill-audio <file.wav>]\n"
    "                     [--engine magenta|edsl|null]\n"
    "\n"
    "  --engine     which backend: magenta (MLX), edsl (eacp GPU: the\n"
    "               Depthformer LM, or recorded tokens with\n"
    "               MAGNETA_EDSL_SOURCE=replay; takes --model as its codec\n"
    "               .safetensors weights if given one), or null.\n"
    "               Default: $MAGNETA_ENGINE, else the build's default.\n"
    "  --model      an exported .mlxfn, or the folder holding one. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/models/mrt2_small\n"
    "  --resources  the folder holding musiccoca/. Default:\n"
    "               $MAGENTA_HOME/magenta-rt-v3/resources\n"
    "  --prompt     the text prompt. Default: \"funky drums and bass\"\n"
    "  --seconds    how much audio to render. Default: 20\n"
    "  --output     the WAV to write. Default: test_<prompt>.wav\n"
    "  --block      samples per render() call, like a device block. Default: 512\n"
    "  --prefill-silence\n"
    "               fill the model's context with silence after load (the\n"
    "               MRT2 app's silent prefill), where the engine can.\n"
    "  --prefill-audio\n"
    "               fill it from a 48 kHz WAV instead (mono is doubled; at\n"
    "               most 28 s are used, the first and last second dropped).\n"
    "\n"
    "  Pulls at real-time pace and never opens an audio device.\n";

struct Arguments
{
    MRT::ModelPaths paths = MRT::getDefaultModelPaths();
    std::string prompt = "funky drums and bass";
    std::string output;
    double seconds = 20.0;
    int block = 512;
    MRT::Sampling sampling;
    bool prefillSilence = false;
    std::string prefillAudio;
    std::optional<MRT::EngineKind> engine;
    bool understood = true;
};

std::string toFileStem(const std::string& text)
{
    auto stem = std::string {};

    for (auto c: text)
    {
        if (std::isalnum((unsigned char) c))
            stem += (char) std::tolower((unsigned char) c);
        else if (!stem.empty() && stem.back() != '_')
            stem += '_';
    }

    while (!stem.empty() && stem.back() == '_')
        stem.pop_back();

    return stem.empty() ? "untitled" : stem;
}

Arguments parseArguments(int argc, char* argv[])
{
    auto arguments = Arguments {};

    for (auto i = 1; i < argc; ++i)
    {
        const auto argument = std::string_view {argv[i]};
        const auto hasValue = i + 1 < argc;

        if (argument == "--model" && hasValue)
            arguments.paths.model = argv[++i];
        else if (argument == "--resources" && hasValue)
            arguments.paths.resources = argv[++i];
        else if (argument == "--prompt" && hasValue)
            arguments.prompt = argv[++i];
        else if (argument == "--output" && hasValue)
            arguments.output = argv[++i];
        else if (argument == "--seconds" && hasValue)
            arguments.seconds = std::atof(argv[++i]);
        else if (argument == "--block" && hasValue)
            arguments.block = std::atoi(argv[++i]);
        else if (argument == "--temperature" && hasValue)
            arguments.sampling.temperature = (float) std::atof(argv[++i]);
        else if (argument == "--topk" && hasValue)
            arguments.sampling.topK = std::atoi(argv[++i]);
        else if (argument == "--guidance" && hasValue)
            arguments.sampling.guidance = (float) std::atof(argv[++i]);
        else if (argument == "--note-guidance" && hasValue)
            arguments.sampling.noteGuidance = (float) std::atof(argv[++i]);
        else if (argument == "--drum-guidance" && hasValue)
            arguments.sampling.drumGuidance = (float) std::atof(argv[++i]);
        else if (argument == "--prefill-silence")
            arguments.prefillSilence = true;
        else if (argument == "--prefill-audio" && hasValue)
            arguments.prefillAudio = argv[++i];
        else if (argument == "--engine" && hasValue)
        {
            arguments.engine = MRT::parseEngineKind(argv[++i]);
            arguments.understood = arguments.understood && arguments.engine.has_value();
        }
        else
            arguments.understood = false;
    }

    if (arguments.seconds <= 0.0 || arguments.block <= 0)
        arguments.understood = false;

    if (arguments.output.empty())
        arguments.output = "test_" + toFileStem(arguments.prompt) + ".wav";

    return arguments;
}

double secondsSince(Clock::time_point start)
{
    return std::chrono::duration<double>(Clock::now() - start).count();
}

const char* describe(MRT::PromptState state)
{
    switch (state)
    {
        case MRT::PromptState::None:
            return "none";
        case MRT::PromptState::Encoding:
            return "encoding";
        case MRT::PromptState::Ready:
            return "ready";
        case MRT::PromptState::Failed:
            return "failed";
    }

    return "?";
}

// The prompt is encoded on the backend's worker after load; waits for it so
// the render starts with the style asked for rather than the default one.
MRT::PromptState waitForPrompt(MRT::Engine& engine, double timeoutSeconds)
{
    const auto start = Clock::now();

    while (secondsSince(start) < timeoutSeconds)
    {
        const auto state = engine.getPromptState();

        if (state == MRT::PromptState::Ready || state == MRT::PromptState::Failed)
            return state;

        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    return engine.getPromptState();
}

bool writeWav(const std::string& path,
              const std::vector<float>& left,
              const std::vector<float>& right)
{
    auto sink = MakeASound::Files::FileSink {MakeASound::FilePath {path}};

    if (!sink.isOpen())
        return false;

    auto options = MakeASound::Files::WavWriterOptions {};
    options.sampleRate = MRT::engineSampleRate;
    options.numChannels = MRT::engineChannels;
    options.bitDepth = MakeASound::Files::BitDepth::float32;

    auto writer = MakeASound::Files::WavWriter {};

    if (!writer.open(sink, options))
        return false;

    const float* channels[] = {left.data(), right.data()};

    if (!writer.write(channels, (int) left.size()))
        return false;

    return writer.finish() && sink.close();
}

// A 48 kHz WAV as interleaved stereo (mono doubled, channels past two
// ignored); empty when it cannot be read or runs at another rate.
std::vector<float> readStereoWav(const std::string& path)
{
    auto source = MakeASound::Files::FileSource {MakeASound::FilePath {path}};
    auto reader = MakeASound::Files::WavReader {};

    if (!reader.open(source) || reader.sampleRate() != MRT::engineSampleRate
        || reader.numChannels() < 1)
        return {};

    const auto frames = (int) std::min<std::int64_t>(reader.numFrames(), 1 << 30);
    auto channels = std::vector<std::vector<float>>((size_t) reader.numChannels(),
                                                    std::vector<float>((size_t) frames));
    auto pointers = std::vector<float*> {};

    for (auto& channel: channels)
        pointers.push_back(channel.data());

    if (!reader.read(0, frames, pointers.data()))
        return {};

    const auto& left = channels[0];
    const auto& right = channels.size() > 1 ? channels[1] : channels[0];
    auto interleaved = std::vector<float>((size_t) frames * 2);

    for (size_t i = 0; i < (size_t) frames; ++i)
    {
        interleaved[2 * i] = left[i];
        interleaved[2 * i + 1] = right[i];
    }

    return interleaved;
}

struct Levels
{
    float peak = 0.f;
    double rms = 0.0;

    // Samples at or past full scale, either channel.
    int clipped = 0;
};

Levels measure(const std::vector<float>& left, const std::vector<float>& right)
{
    auto levels = Levels {};
    auto sumOfSquares = 0.0;

    for (size_t i = 0; i < left.size(); ++i)
    {
        levels.peak = std::max({levels.peak, std::abs(left[i]), std::abs(right[i])});
        levels.clipped += (std::abs(left[i]) >= 0.999f) + (std::abs(right[i]) >= 0.999f);
        sumOfSquares += (double) left[i] * left[i] + (double) right[i] * right[i];
    }

    if (!left.empty())
        levels.rms = std::sqrt(sumOfSquares / (2.0 * (double) left.size()));

    return levels;
}

double toDecibels(double gain)
{
    return gain > 0.0 ? 20.0 * std::log10(gain) : -999.0;
}

int run(const Arguments& arguments)
{
    auto engine = arguments.engine ? MRT::createEngine(*arguments.engine)
                                   : MRT::createDefaultEngine();

    if (engine == nullptr)
    {
        std::printf("that engine is not in this build\n");
        return 2;
    }

    std::printf("engine:     %s\n", engine->getName().c_str());
    std::printf("model:      %s\n", arguments.paths.model.c_str());
    std::printf("resources:  %s\n", arguments.paths.resources.c_str());
    std::printf("prompt:     \"%s\"\n", arguments.prompt.c_str());
    std::fflush(stdout);

    engine->setPrompt(arguments.prompt);
    engine->setSampling(arguments.sampling);

    const auto loadStart = Clock::now();

    if (auto result = engine->load(arguments.paths); !result.ok)
    {
        std::printf("load failed: %s\n", result.error.c_str());
        return 1;
    }

    const auto loadSeconds = secondsSince(loadStart);
    std::printf("load:       %.2f s\n", loadSeconds);

    const auto promptStart = Clock::now();
    const auto promptState = waitForPrompt(*engine, 30.0);
    std::printf("prompt:     %s after %.2f s\n",
                describe(promptState),
                secondsSince(promptStart));
    std::fflush(stdout);

    if (!arguments.prefillAudio.empty())
    {
        const auto clip = readStereoWav(arguments.prefillAudio);

        if (clip.empty())
        {
            std::printf("prefill:    cannot read %s as a 48 kHz WAV\n",
                        arguments.prefillAudio.c_str());
            return 1;
        }

        const auto prefillStart = Clock::now();
        const auto prefill = engine->prefillAudio(clip.data(), (int) (clip.size() / 2));

        std::printf("prefill:    %s (%.1f s of audio) after %.2f s%s%s\n",
                    prefill.ok ? "audio" : "failed",
                    (double) clip.size() / 2 / MRT::engineSampleRate,
                    secondsSince(prefillStart),
                    prefill.ok ? "" : ": ",
                    prefill.error.c_str());
        std::fflush(stdout);
    }

    if (arguments.prefillSilence)
    {
        const auto prefillStart = Clock::now();
        const auto prefill = engine->prefillSilence();

        std::printf("prefill:    %s after %.2f s%s%s\n",
                    prefill.ok ? "silence" : "failed",
                    secondsSince(prefillStart),
                    prefill.ok ? "" : ": ",
                    prefill.error.c_str());
        std::fflush(stdout);
    }

    const auto totalSamples =
        (size_t) std::llround(arguments.seconds * MRT::engineSampleRate);
    const auto block = (size_t) arguments.block;

    auto left = std::vector<float>(totalSamples, 0.f);
    auto right = std::vector<float>(totalSamples, 0.f);

    const auto blockDuration =
        std::chrono::duration<double>((double) block / MRT::engineSampleRate);

    const auto startStart = Clock::now();
    engine->start();
    const auto startSeconds = secondsSince(startStart);

    // Blocks the generator had not filled, counted only once audio has begun:
    // before that the wait is the priming, not a dropout.
    auto underrunBlocks = 0;
    auto underrunTimes = std::vector<double> {};
    auto startupBlocks = 0;
    auto firstAudioSeconds = -1.0;
    auto framesMilliseconds = std::vector<float> {};

    const auto renderStart = Clock::now();
    auto deadline = renderStart;
    auto written = size_t {0};

    // Hard stop well past real time, in case the generator stalls.
    const auto giveUpAfter = arguments.seconds * 3.0 + 10.0;

    while (written < totalSamples && secondsSince(renderStart) < giveUpAfter)
    {
        deadline += std::chrono::duration_cast<Clock::duration>(blockDuration);
        std::this_thread::sleep_until(deadline);

        const auto count = std::min(block, totalSamples - written);
        const auto ok = engine->render(left.data() + written,
                                       right.data() + written,
                                       (int) count);

        if (firstAudioSeconds < 0.0)
        {
            const auto anySound =
                std::any_of(left.begin() + (long) written,
                            left.begin() + (long) (written + count),
                            [](float s) { return s != 0.f; })
                || std::any_of(right.begin() + (long) written,
                               right.begin() + (long) (written + count),
                               [](float s) { return s != 0.f; });

            if (!anySound)
            {
                // Nothing yet: drop the silence rather than record it, so the
                // file starts with the music.
                ++startupBlocks;
                continue;
            }

            firstAudioSeconds = secondsSince(startStart);
        }

        if (!ok)
        {
            ++underrunBlocks;
            underrunTimes.push_back((double) written / MRT::engineSampleRate);
        }

        written += count;

        if (const auto metrics = engine->getMetrics(); metrics.frameMilliseconds > 0.f)
            framesMilliseconds.push_back(metrics.frameMilliseconds);
    }

    const auto renderSeconds = secondsSince(renderStart);
    const auto metrics = engine->getMetrics();
    engine->stop();

    left.resize(written);
    right.resize(written);

    const auto audioSeconds = (double) written / MRT::engineSampleRate;

    auto meanFrame = 0.0;
    auto maxFrame = 0.f;

    for (auto ms: framesMilliseconds)
    {
        meanFrame += ms;
        maxFrame = std::max(maxFrame, ms);
    }

    if (!framesMilliseconds.empty())
        meanFrame /= (double) framesMilliseconds.size();

    // A frame is 40 ms of audio; the real-time factor is compute over that.
    constexpr auto frameBudgetMs = 1000.0 * 1920.0 / MRT::engineSampleRate;
    const auto rtf = meanFrame / frameBudgetMs;

    const auto levels = measure(left, right);
    const auto keptUp = underrunBlocks == 0 && written == totalSamples;

    std::printf("start():    %.3f s (priming)\n", startSeconds);
    std::printf("first audio %.3f s after start() (%d silent blocks skipped)\n",
                firstAudioSeconds,
                startupBlocks);
    std::printf("rendered:   %.2f s of audio in %.2f s wall\n", audioSeconds, renderSeconds);
    std::printf("frame time: mean %.2f ms, max %.2f ms (budget %.1f ms)\n",
                meanFrame,
                maxFrame,
                frameBudgetMs);
    std::printf("RTF:        %.3f (compute / audio time; < 1 is faster than real time)\n",
                rtf);
    std::printf("underruns:  %d blocks of %zu samples (engine dropped frames: %llu)\n",
                underrunBlocks,
                block,
                (unsigned long long) metrics.underruns);

    if (!underrunTimes.empty())
    {
        std::printf("            at");

        for (size_t i = 0; i < underrunTimes.size() && i < 10; ++i)
            std::printf(" %.2f s", underrunTimes[i]);

        std::printf("%s\n", underrunTimes.size() > 10 ? " ..." : "");
    }

    std::printf("kept up:    %s\n", keptUp ? "yes" : "no");
    std::printf("peak:       %.4f (%.1f dBFS), %d samples at full scale\n",
                levels.peak,
                toDecibels(levels.peak),
                levels.clipped);
    std::printf("RMS:        %.4f (%.1f dBFS)\n", levels.rms, toDecibels(levels.rms));

    if (written == 0)
    {
        std::printf("no audio came out of the engine; nothing written\n");
        return 1;
    }

    if (!writeWav(arguments.output, left, right))
    {
        std::printf("could not write %s\n", arguments.output.c_str());
        return 1;
    }

    std::printf("wrote:      %s\n", arguments.output.c_str());

    return levels.rms > 1e-5 ? 0 : 3;
}
} // namespace
} // namespace MagnetaRender

int main(int argc, char* argv[])
{
    const auto arguments = MagnetaRender::parseArguments(argc, argv);

    if (!arguments.understood)
    {
        std::printf("%s", MagnetaRender::usage);
        return 2;
    }

    return MagnetaRender::run(arguments);
}
