#include "MagentaEngine.h"

#include <MagnetaRT/Engine/ModelFiles.h>

#include <magentart/realtime_runner.h>

#include <algorithm>
#include <exception>
#include <vector>

namespace MRT
{
namespace
{
// MLXEngine's status codes for the text encoder and the quantizer.
constexpr auto statusInFlight = 1;
constexpr auto statusDone = 2;
constexpr auto statusFailed = 3;

// The runner's ring buffer holds 2048 samples unless told otherwise, and a
// frame is 1920: the inference thread can only write once 128 or fewer are
// left, so any device block over 128 samples finds the buffer short about once
// a frame, however fast the model is. 4096 — the middle of the AUv3's 2048 /
// 4096 / 8192 choices — leaves room for a whole frame plus a device block,
// at about 85 ms of latency.
constexpr auto ringBufferSamples = 4096;
} // namespace

MagentaEngine::MagentaEngine()
    : runner(makeOwned<magentart::core::RealtimeRunner>())
{
}

// The runner's destructor joins its inference thread; the audio stream has to
// be closed before this runs, which the app's member order sees to.
MagentaEngine::~MagentaEngine()
{
    stop();
    runner->unload();
}

std::string MagentaEngine::getName() const
{
    return "Magenta RealTime (MLX)";
}

LoadResult MagentaEngine::load(const ModelPaths& paths)
{
    if (const auto missing = describeMissingFiles(paths); !missing.empty())
        return {false, missing};

    const auto modelFile = findModelFile(paths.model);

    stop();
    loaded = false;

    try
    {
        if (!runner->init_assets(paths.resources.c_str()))
            return {false,
                    drainLogs("the MusicCoCa assets did not load from "
                              + paths.resources)};

        if (!runner->load_model(modelFile.c_str()))
            return {false, drainLogs("the model did not load from " + modelFile)};
    }
    catch (const std::exception& failure)
    {
        return {false, drainLogs(failure.what())};
    }

    // load_model starts the runner's inference thread straight away; here the
    // app decides when it generates.
    runner->stop();
    runner->set_buffer_size(ringBufferSamples);
    loaded = true;

    auto lock = std::scoped_lock {settingsLock};
    applySampling(sampling);
    applyPrompt(prompt);

    return {true, {}};
}

void MagentaEngine::unload()
{
    stop();
    loaded = false;
    runner->unload();
}

bool MagentaEngine::isLoaded() const
{
    return loaded;
}

// The runner resets the model state, re-blends the prompt and primes its ring
// buffer with three frames before the thread starts — 120 ms of audio, and the
// time it takes to generate them.
void MagentaEngine::start()
{
    if (!loaded || running)
        return;

    runner->start();
    running = true;
}

void MagentaEngine::stop()
{
    if (!running)
        return;

    running = false;
    runner->stop();
}

bool MagentaEngine::isRunning() const
{
    return running;
}

void MagentaEngine::setPrompt(const std::string& text)
{
    auto lock = std::scoped_lock {settingsLock};
    prompt = text;

    if (loaded)
        applyPrompt(prompt);
}

// One slot at full weight. The runner blends up to six prompts by weight and
// starts with two slots at a half each, so the weights are set with the text
// or the second, empty slot would carry half the style.
void MagentaEngine::applyPrompt(const std::string& text)
{
    if (text.empty())
        return;

    const auto weights = std::vector<float> {1.f};

    runner->set_text_prompts({text}, weights);
    runner->set_blend_weights(weights.data(), (int) weights.size());
}

PromptState MagentaEngine::getPromptState() const
{
    if (!loaded)
        return PromptState::None;

    const auto text = runner->get_text_encoder_status();
    const auto quantizer = runner->get_quantizer_status();

    if (text == statusFailed || quantizer == statusFailed)
        return PromptState::Failed;

    if (text == statusInFlight || quantizer == statusInFlight)
        return PromptState::Encoding;

    if (text == statusDone)
        return PromptState::Ready;

    return PromptState::None;
}

void MagentaEngine::setSampling(const Sampling& samplingToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    sampling = clamped(samplingToUse);

    applySampling(sampling);
}

// The runner's setters are atomics on the engine, safe before a model is
// loaded and picked up by the next frame after.
void MagentaEngine::applySampling(const Sampling& samplingToUse)
{
    runner->set_temperature(samplingToUse.temperature);
    runner->set_top_k(samplingToUse.topK);
    runner->set_cfg_musiccoca(samplingToUse.guidance);
}

Sampling MagentaEngine::getSampling() const
{
    auto lock = std::scoped_lock {settingsLock};
    return sampling;
}

// read_audio_stereo is lock-free — two SPSC ring buffers and the runner's
// volume and envelope atomics — and zero-pads what it does not have. Stopped,
// there is nothing generating, so an empty buffer is silence rather than an
// underrun and the runner is not asked.
bool MagentaEngine::render(float* left, float* right, int count) noexcept
{
    if (!running.load(std::memory_order_acquire))
    {
        std::fill(left, left + count, 0.f);
        std::fill(right, right + count, 0.f);

        return true;
    }

    return runner->read_audio_stereo(left, right, (std::size_t) count, false);
}

EngineMetrics MagentaEngine::getMetrics() const
{
    const auto engineMetrics = runner->get_metrics();

    auto result = EngineMetrics {};
    result.frameMilliseconds = engineMetrics.total_ms;
    result.bufferedSamples = (int) engineMetrics.buffer_available;
    result.bufferCapacity = (int) runner->get_buffer_size();
    result.underruns = engineMetrics.dropped_frames;

    return result;
}

std::string MagentaEngine::drainLogs(const std::string& headline)
{
    auto message = headline;

    for (const auto& line: runner->get_logs())
        message += "\n" + line;

    return message;
}
} // namespace MRT
