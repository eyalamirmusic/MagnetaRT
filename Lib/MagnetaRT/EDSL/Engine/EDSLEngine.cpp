#include "EDSLEngine.h"
#include "DepthformerTokenSource.h"
#include "MusicCoCaEncoder.h"
#include "ReplayTokenSource.h"

#include <MagnetaRT/EDSL/Codec/SpectroStreamDecoder.h>
#include <MagnetaRT/EDSL/Weights/SafeTensors.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <MagnetaRT/EDSL/Codec/CopyBlocks.h>

#include <eacp/GPU/Device/Device.h>

#if defined(__APPLE__)
#include <eacp/Core/ObjC/AutoReleasePool.h>
#include <pthread.h>
#include <sys/qos.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <sstream>

namespace MRT::EDSL
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr auto samplesPerFrame = SpectroStreamDecoder::samplesPerFrame;

// How long the inference thread sleeps between looks at the ring when it is
// full. A frame is 40 ms, so this wakes it within a few percent of one.
constexpr auto idlePoll = std::chrono::milliseconds(2);

// "musiccoca:t0,...,t11" -> the 12 tokens, as magentart parses its override.
bool parseStyleOverride(const std::string& text, StyleTokens& tokens)
{
    static constexpr std::string_view prefix = "musiccoca:";

    if (text.rfind(prefix, 0) != 0)
        return false;

    auto stream = std::stringstream {text.substr(prefix.size())};
    auto item = std::string {};
    auto count = 0;

    while (std::getline(stream, item, ','))
    {
        try
        {
            if (count >= styleTokenCount)
                return false;

            tokens[(size_t) count++] = std::stoi(item);
        }
        catch (const std::exception&)
        {
            return false;
        }
    }

    return count == styleTokenCount;
}
} // namespace

std::string getEdslDirectory()
{
    return (std::filesystem::path {getMagentaHome()} / "edsl").string();
}

std::string findEdslWeights(const ModelPaths& paths)
{
    if (std::filesystem::path {paths.model}.extension() == ".safetensors")
        return paths.model;

    return (std::filesystem::path {getEdslDirectory()} / "mrt2_small_weights.safetensors")
        .string();
}

std::string getDefaultReplayCodesPath()
{
    if (const auto* override = std::getenv("MAGNETA_EDSL_CODES"); override && *override)
        return override;

    return (std::filesystem::path {getEdslDirectory()} / "reference"
            / "codec_reference.safetensors")
        .string();
}

// The Depthformer, or with MAGNETA_EDSL_SOURCE=replay the recorded codes.
OwningPointer<FrameTokenSource> makeDefaultTokenSource()
{
    if (const auto* name = std::getenv("MAGNETA_EDSL_SOURCE"); name && std::string {name} == "replay")
        return makeOwned<ReplayTokenSource>(getDefaultReplayCodesPath());

    return makeOwned<DepthformerTokenSource>();
}

EDSLEngine::EDSLEngine()
    : EDSLEngine(makeDefaultTokenSource())
{
}

EDSLEngine::EDSLEngine(OwningPointer<FrameTokenSource> sourceToUse)
    : source(std::move(sourceToUse))
{
    ring.prepare(ringSamples);
}

// The audio stream has to be closed before this runs, as for MagentaEngine.
EDSLEngine::~EDSLEngine()
{
    unload();
}

std::string EDSLEngine::getName() const
{
    return "Magenta RealTime (eacp GPU, " + source->getName() + ")";
}

LoadResult EDSLEngine::load(const ModelPaths& paths)
{
    unload();

    if (const auto* qos = std::getenv("MAGNETA_EDSL_QOS"); qos && *qos)
        performance.interactiveThread = std::atoi(qos) != 0;

    if (const auto* keep = std::getenv("MAGNETA_EDSL_KEEPALIVE_US"); keep && *keep)
        performance.gpuKeepAliveMicroseconds = std::max(0, std::atoi(keep));

    if (const auto* quantize = std::getenv("MAGNETA_EDSL_QUANTIZE"); quantize && *quantize)
        output.quantizeToInt16 = std::atoi(quantize) != 0;

    const auto weights = findEdslWeights(paths);

    if (!std::filesystem::exists(weights))
        return {false, "no EDSL weights at " + weights
                           + " (Tools/Reference/export_weights.py writes them)"};

    auto promise = std::promise<LoadResult> {};
    auto result = promise.get_future();

    {
        auto lock = std::scoped_lock {commandLock};
        pending = Command::None;
        commandsDone = commandsPosted = 0;
    }

    worker = std::thread([this, weights, &promise] { runInference(weights, &promise); });

    auto outcome = result.get();

    if (!outcome.ok)
    {
        worker.join();
        return outcome;
    }

    // The prompt encoder: its own thread, brought up here so load() returns
    // with it ready (or with the reason it is not). A failure is not a failed
    // load — the engine still plays, it just cannot take text prompts.
    auto encoderReadyPromise = std::promise<std::string> {};
    auto encoderResult = encoderReadyPromise.get_future();
    promptWorker = std::thread(
        [this, resources = paths.resources, &encoderReadyPromise]
        { runPromptEncoder(resources, &encoderReadyPromise); });

    const auto encoderProblem = encoderResult.get();

    if (!encoderProblem.empty())
        promptWorker.join();

    {
        auto lock = std::scoped_lock {settingsLock};
        encoderReady = encoderProblem.empty();
        encoderError = encoderProblem;
        applyPromptLocked();
    }

    loaded = true;
    return outcome;
}

void EDSLEngine::unload()
{
    stop();

    if (worker.joinable())
    {
        post(Command::Quit);
        worker.join();
    }

    stopPromptEncoder();

    {
        auto lock = std::scoped_lock {settingsLock};
        encoderReady = false;
    }

    loaded = false;
}

bool EDSLEngine::isLoaded() const
{
    return loaded;
}

void EDSLEngine::start()
{
    if (!loaded || running)
        return;

    underruns.store(0, std::memory_order_relaxed);
    post(Command::Start);
    running.store(true, std::memory_order_release);
}

void EDSLEngine::stop()
{
    if (!running)
        return;

    running.store(false, std::memory_order_release);
    post(Command::Stop);
}

bool EDSLEngine::isRunning() const
{
    return running;
}

// Hands the inference thread a command and waits until it has carried it out.
// The controller's calls are serialized by contract, so there is one at a time.
void EDSLEngine::post(Command command)
{
    auto lock = std::unique_lock {commandLock};
    pending = command;
    auto ticket = ++commandsPosted;
    commandChanged.notify_all();
    commandChanged.wait(lock, [&] { return commandsDone >= ticket; });
}

void EDSLEngine::runInference(std::string weightsPath, std::promise<LoadResult>* promise)
{
#if defined(__APPLE__)
    if (performance.interactiveThread)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    // Everything GPU-side is made, used and released on this thread, on this
    // thread's own Device.
    auto device = eacp::GPU::Device {};
    auto file = std::optional<SafeTensorsFile> {};
    auto decoder = std::unique_ptr<SpectroStreamDecoder> {};
    auto result = LoadResult {true, {}};

    // The keep-alive: one float copied into another, the smallest dispatch
    // there is.
    const auto keepAliveInterval = std::chrono::microseconds(performance.gpuKeepAliveMicroseconds);
    auto keepAlive = std::optional<CopyBlocks> {};
    auto keepAliveIn = std::optional<eacp::GPU::Buffer> {};
    auto keepAliveOut = std::optional<eacp::GPU::Buffer> {};

    try
    {
        file.emplace(weightsPath);

        if (!file->isValid())
            result = {false, file->error()};
        else
        {
            decoder = std::make_unique<SpectroStreamDecoder>(*file, device);
            decoder->setOutputStage(output.gain, output.quantizeToInt16, output.limit);
            result = source->prepare(device);
        }

        if (result.ok && keepAliveInterval.count() > 0)
        {
            const float zero[4] = {};
            keepAlive.emplace();
            keepAlive->prepare(device);
            keepAliveIn.emplace(device.makeBuffer(zero, 16, eacp::GPU::BufferUsage::Storage));
            keepAliveOut.emplace(device.makeBuffer(zero, 16, eacp::GPU::BufferUsage::Storage));
        }
    }
    catch (const std::exception& failure)
    {
        result = {false, failure.what()};
    }

    if (!result.ok)
    {
        source->release();
        decoder.reset();
        file.reset();
        promise->set_value(result);
        return;
    }

    promise->set_value(result);

    auto finish = [this]
    {
        auto lock = std::scoped_lock {commandLock};
        ++commandsDone;
        commandChanged.notify_all();
    };

    auto pokeGpu = [&]
    {
#if defined(__APPLE__)
        auto pool = eacp::ObjC::AutoReleasePool {};
#endif
        auto commands = device.makeCommandBuffer();

        {
            auto pass = commands.beginCompute();
            keepAlive->input = *keepAliveIn;
            keepAlive->output = *keepAliveOut;
            keepAlive->dispatch(pass, 1, 1, 1, 1);
        }

        commands.commit();
    };

    while (true)
    {
        auto command = Command::None;
        const auto idle = generating && keepAlive.has_value();

        if (idle)
            pokeGpu();

        {
            auto lock = std::unique_lock {commandLock};
            commandChanged.wait_for(lock,
                                    idle ? std::chrono::duration_cast<std::chrono::microseconds>(
                                        keepAliveInterval)
                                         : std::chrono::duration_cast<std::chrono::microseconds>(
                                             idlePoll),
                                    [&] { return pending != Command::None; });
            command = pending;
            pending = Command::None;
        }

        if (command == Command::Quit)
            break;

        if (command == Command::Start)
        {
            // Nothing reads the ring until start() returns.
            ring.reset();
            source->reset();
            decoder->reset();
            framesMade = 0;

            for (auto i = 0; i < primeFrames; ++i)
                produceFrame(*decoder);

            generating = true;
            finish();
        }
        else if (command == Command::Stop)
        {
            generating = false;
            finish();
        }

        while (generating && ring.capacity() - ring.available() >= samplesPerFrame)
        {
            {
                auto lock = std::scoped_lock {commandLock};

                if (pending != Command::None)
                    break;
            }

            produceFrame(*decoder);
        }
    }

    generating = false;
    source->release();
    keepAlive.reset();
    keepAliveIn.reset();
    keepAliveOut.reset();
    decoder.reset();
    file.reset();
    finish();
}

void EDSLEngine::setOutput(const Output& outputToUse)
{
    output = outputToUse;
}

EDSLEngine::Output EDSLEngine::getOutput() const
{
    return output;
}

void EDSLEngine::setPerformance(const Performance& performanceToUse)
{
    performance = performanceToUse;
}

EDSLEngine::Performance EDSLEngine::getPerformance() const
{
    return performance;
}

FrameControls EDSLEngine::snapshotControls()
{
    auto controls = FrameControls {};
    auto lock = std::scoped_lock {settingsLock};
    controls.sampling = sampling;
    controls.hasStyle = hasStyle;
    controls.style = style;
    controls.frameIndex = framesMade;
    return controls;
}

void EDSLEngine::produceFrame(SpectroStreamDecoder& decoder)
{
    const auto start = Clock::now();

    std::int32_t codes[styleTokenCount] = {};
    float audio[samplesPerFrame * 2] = {};

    if (source->nextFrame(snapshotControls(), codes))
        decoder.decode(codes, audio);

    ring.writeInterleaved(audio, samplesPerFrame);
    ++framesMade;

    frameMilliseconds.store(
        (float) std::chrono::duration<double, std::milli>(Clock::now() - start).count(),
        std::memory_order_relaxed);
}

void EDSLEngine::setPrompt(const std::string& text)
{
    auto lock = std::scoped_lock {settingsLock};
    prompts = makeSinglePrompt(text);
    promptSlot = text.empty() ? -1 : 0;
    prompt = text;
    applyPromptLocked();
}

// One style at a time: the heaviest active text slot's, encoded only when
// that text changes.
void EDSLEngine::choosePromptLocked()
{
    auto chosen = -1;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        const auto& candidate = prompts[(size_t) slot];

        if (candidate.kind != PromptKind::Text || !candidate.isActive())
            continue;

        if (chosen < 0 || candidate.weight > prompts[(size_t) chosen].weight)
            chosen = slot;
    }

    promptSlot = chosen;

    // As MagentaEngine: with nothing in any slot, the style playing is kept.
    if (chosen < 0)
        return;

    if (const auto& text = prompts[(size_t) chosen].text; text != prompt)
    {
        prompt = text;
        applyPromptLocked();
    }
}

void EDSLEngine::setPrompts(const Prompts& promptsToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    prompts = promptsToUse;

    for (auto& slot: prompts)
        slot.weight = promptWeightRange.clamp(slot.weight);

    choosePromptLocked();
}

Prompts EDSLEngine::getPrompts() const
{
    auto lock = std::scoped_lock {settingsLock};
    return prompts;
}

void EDSLEngine::setPromptWeights(const PromptWeights& weights)
{
    const auto value = clamped(weights);

    auto lock = std::scoped_lock {settingsLock};

    for (auto i = 0u; i < prompts.size(); ++i)
        prompts[i].weight = value[i];

    choosePromptLocked();
}

void EDSLEngine::setAudioPrompt(int, const std::string&, const float*, int)
{
}

PromptState EDSLEngine::getPromptState(int slot) const
{
    auto lock = std::scoped_lock {settingsLock};
    return slot >= 0 && slot == promptSlot ? promptState : PromptState::None;
}

void EDSLEngine::applyPromptLocked()
{
    ++promptGeneration;

    auto tokens = StyleTokens {};

    if (parseStyleOverride(prompt, tokens))
    {
        style = tokens;
        hasStyle = true;
        promptState = PromptState::Ready;
    }
    else if (prompt.empty())
    {
        hasStyle = false;
        promptState = PromptState::None;
    }
    else if (encoderReady)
    {
        // The current style plays on until the new one is ready.
        promptState = PromptState::Encoding;

        auto queue = std::scoped_lock {promptLock};
        requestedText = prompt;
        requestedGeneration = promptGeneration;
        promptRequested = true;
        promptChanged.notify_all();
    }
    else
    {
        hasStyle = false;
        promptState = PromptState::Failed;
    }
}

void EDSLEngine::runPromptEncoder(std::string resources, std::promise<std::string>* ready)
{
    // Constructed, used and destroyed here only: TFLite interpreters are not
    // thread-safe, and this thread is the only one that is slow on purpose.
    auto encoder = MusicCoCaEncoder {resources};
    ready->set_value(encoder.isValid() ? std::string {} : encoder.error());

    if (!encoder.isValid())
        return;

    while (true)
    {
        auto text = std::string {};
        auto generation = std::uint64_t {0};

        {
            auto lock = std::unique_lock {promptLock};
            promptChanged.wait(lock, [&] { return promptRequested || promptQuit; });

            if (promptQuit)
                return;

            text = requestedText;
            generation = requestedGeneration;
            promptRequested = false;
        }

        auto tokens = StyleTokens {};
        const auto ok = encoder.encode(text, tokens);

        auto lock = std::scoped_lock {settingsLock};

        if (generation != promptGeneration)
            continue; // replaced while it encoded

        if (ok)
        {
            style = tokens;
            hasStyle = true;
            promptState = PromptState::Ready;
        }
        else
        {
            encoderError = encoder.error();
            promptState = PromptState::Failed;
        }
    }
}

void EDSLEngine::stopPromptEncoder()
{
    if (!promptWorker.joinable())
        return;

    {
        auto lock = std::scoped_lock {promptLock};
        promptQuit = true;
        promptChanged.notify_all();
    }

    promptWorker.join();

    auto lock = std::scoped_lock {promptLock};
    promptQuit = false;
    promptRequested = false;
}

bool EDSLEngine::canEncodePrompts() const
{
    auto lock = std::scoped_lock {settingsLock};
    return encoderReady;
}

std::string EDSLEngine::getPromptEncoderError() const
{
    auto lock = std::scoped_lock {settingsLock};
    return encoderError;
}

PromptState EDSLEngine::getPromptState() const
{
    auto lock = std::scoped_lock {settingsLock};
    return promptState;
}

void EDSLEngine::setSampling(const Sampling& samplingToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    sampling = clamped(samplingToUse);
}

Sampling EDSLEngine::getSampling() const
{
    auto lock = std::scoped_lock {settingsLock};
    return sampling;
}

Capabilities EDSLEngine::getCapabilities() const
{
    auto capabilities = Capabilities {};

    capabilities.textPrompts = canEncodePrompts();
    capabilities.temperature = true;
    capabilities.topK = true;
    capabilities.styleGuidance = true;
    capabilities.noteGuidance = true;
    capabilities.drumGuidance = true;
    capabilities.frameMetrics = true;

    return capabilities;
}

void EDSLEngine::setGeneration(const Generation& generationToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    generation = clamped(generationToUse);
}

Generation EDSLEngine::getGeneration() const
{
    auto lock = std::scoped_lock {settingsLock};
    return generation;
}

void EDSLEngine::noteOn(int) noexcept
{
}

void EDSLEngine::noteOff(int) noexcept
{
}

void EDSLEngine::setPlayback(const Playback& playbackToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    playback = clamped(playbackToUse);
}

Playback EDSLEngine::getPlayback() const
{
    auto lock = std::scoped_lock {settingsLock};
    auto result = playback;
    result.bufferSamples = ringSamples;
    return result;
}

void EDSLEngine::reset()
{
}

void EDSLEngine::resetToFactory()
{
}

namespace
{
Result notYet(const char* what)
{
    return {false, std::string {what} + " is not in the EDSL engine yet"};
}
} // namespace

std::optional<ContextSnapshot> EDSLEngine::saveContext()
{
    return std::nullopt;
}

Result EDSLEngine::loadContext(const ContextSnapshot&)
{
    return notYet("loading a context");
}

Result EDSLEngine::prefillSilence(int)
{
    return notYet("silent prefill");
}

Result EDSLEngine::prefillAudio(const float*, int)
{
    return notYet("audio prefill");
}

void EDSLEngine::resetUnderruns()
{
    underruns.store(0, std::memory_order_relaxed);
}

// Lock-free: the ring's two atomics and a copy. Stopped, there is nothing
// generating, so an empty ring is silence rather than an underrun.
bool EDSLEngine::render(float* left, float* right, int count) noexcept
{
    auto got = 0;

    if (running.load(std::memory_order_acquire))
        got = ring.read(left, right, count);

    std::fill(left + got, left + count, 0.f);
    std::fill(right + got, right + count, 0.f);

    if (got < count && running.load(std::memory_order_relaxed))
    {
        underruns.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    return true;
}

EngineMetrics EDSLEngine::getMetrics() const
{
    auto metrics = EngineMetrics {};
    metrics.frameMilliseconds = frameMilliseconds.load(std::memory_order_relaxed);
    metrics.bufferedSamples = ring.available();
    metrics.bufferCapacity = ring.capacity();
    metrics.underruns = underruns.load(std::memory_order_relaxed);
    return metrics;
}
} // namespace MRT::EDSL
