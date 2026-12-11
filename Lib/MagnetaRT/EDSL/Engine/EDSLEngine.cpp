#include "EDSLEngine.h"
#include "DepthformerTokenSource.h"
#include "MusicCoCaEncoder.h"
#include "ReplayTokenSource.h"

#include <MagnetaRT/EDSL/Codec/SpectroStreamDecoder.h>
#include <MagnetaRT/EDSL/Codec/SpectroStreamEncoder.h>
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
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <optional>
#include <sstream>
#include <unordered_map>

namespace MRT::EDSL
{
namespace
{
using Clock = std::chrono::steady_clock;

constexpr auto samplesPerFrame = SpectroStreamDecoder::samplesPerFrame;

// How long the inference thread sleeps between looks at the ring when it is
// full. A frame is 40 ms, so this wakes it within a few percent of one.
constexpr auto idlePoll = std::chrono::milliseconds(2);

// The largest ring Playback asks for: what the ring is allocated for.
constexpr auto maxBufferSamples = bufferSizeChoices.back();

double millisecondsSince(Clock::time_point start)
{
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// "musiccoca:t0,...,t11" -> the 12 tokens, as magentart parses its override
// (whitespace around each number allowed, empty items skipped).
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
        const auto first = item.find_first_not_of(" \t\r\n");
        const auto last = item.find_last_not_of(" \t\r\n");

        if (first == std::string::npos)
            continue;

        item = item.substr(first, last - first + 1);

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

// The MRT2 app loops a short clip to fill MusicCoCa's whole 10 s.
std::vector<float> loopToFullLength(const float* samples, int count)
{
    const auto used = std::min(count, audioPromptMaxSamples);
    auto result = std::vector<float>((size_t) audioPromptMaxSamples);

    for (auto i = 0; i < audioPromptMaxSamples; ++i)
        result[(size_t) i] = samples[i % used];

    return result;
}

std::string lowercase(std::string text)
{
    for (auto& c: text)
        c = (char) std::tolower((unsigned char) c);

    return text;
}

// ---- Context snapshots --------------------------------------------------
//
//   "MRTEDSL1"                 8 bytes
//   u32 kind length, kind      the source's getStateKind()
//   u32 frames, frames x 12    i32 codec history, oldest first
//   u64 state length, state    the source's saveState()

constexpr char snapshotMagic[8] = {'M', 'R', 'T', 'E', 'D', 'S', 'L', '1'};

struct ParsedSnapshot
{
    std::string kind;
    std::deque<FrameCodes> history;
    std::span<const std::uint8_t> state;
};

template <typename T>
void put(ContextSnapshot& out, const T& value)
{
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(T));
}

bool parseSnapshot(const ContextSnapshot& snapshot, ParsedSnapshot& parsed, std::string& error)
{
    auto at = std::size_t {0};

    auto take = [&](void* to, std::size_t count)
    {
        if (at + count > snapshot.size())
            return false;

        std::memcpy(to, snapshot.data() + at, count);
        at += count;
        return true;
    };

    char magic[8] = {};

    if (!take(magic, sizeof(magic)) || std::memcmp(magic, snapshotMagic, sizeof(magic)) != 0)
    {
        error = "not an EDSL engine context";
        return false;
    }

    auto kindLength = std::uint32_t {};

    if (!take(&kindLength, 4) || at + kindLength > snapshot.size())
    {
        error = "the context is cut short";
        return false;
    }

    parsed.kind.assign(reinterpret_cast<const char*>(snapshot.data() + at), kindLength);
    at += kindLength;

    auto frames = std::uint32_t {};

    if (!take(&frames, 4) || frames > (std::uint32_t) EDSLEngine::codecHistoryFrames)
    {
        error = "the context's codec history is invalid";
        return false;
    }

    parsed.history.clear();

    for (auto f = 0u; f < frames; ++f)
    {
        auto codes = FrameCodes {};

        if (!take(codes.data(), sizeof(codes)))
        {
            error = "the context is cut short";
            return false;
        }

        for (auto code: codes)
        {
            if (code < 0 || code >= 1024)
            {
                error = "the context's codec history holds an invalid code";
                return false;
            }
        }

        parsed.history.push_back(codes);
    }

    auto stateLength = std::uint64_t {};

    if (!take(&stateLength, 8) || at + stateLength != snapshot.size())
    {
        error = "the context has the wrong size";
        return false;
    }

    parsed.state = std::span<const std::uint8_t> {snapshot.data() + at, (size_t) stateLength};
    return true;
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

std::string getEdslEncoderWeightsPath()
{
    if (const auto* override = std::getenv("MAGNETA_EDSL_ENCODER"); override && *override)
        return override;

    return (std::filesystem::path {getEdslDirectory()} / "spectrostream_encoder.safetensors")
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

// ---- Envelope ------------------------------------------------------------

void EDSLEngine::Envelope::setAttackSamples(float samples)
{
    attack = 1.0f - std::exp(-4.60517f / samples);
}

void EDSLEngine::Envelope::setReleaseSamples(float samples)
{
    release = 1.0f - std::exp(-4.60517f / samples);
}

float EDSLEngine::Envelope::tick(float target) noexcept
{
    auto current = value.load(std::memory_order_relaxed);
    auto next = current;

    do
    {
        const auto alpha = target > current ? attack : release;
        next = current + (target - current) * alpha;
    } while (!value.compare_exchange_weak(current, next, std::memory_order_relaxed));

    return next;
}

// ---- Lifecycle -------------------------------------------------------------

EDSLEngine::EDSLEngine()
    : EDSLEngine(makeDefaultTokenSource())
{
}

EDSLEngine::EDSLEngine(OwningPointer<FrameTokenSource> sourceToUse)
    : source(std::move(sourceToUse))
{
    ring.prepare(maxBufferSamples);
    ring.setCapacity(playback.bufferSamples);

    // RealtimeRunner's: the reset fade over a frame, the gate opening over a
    // frame and closing over a second.
    resetEnvelope.setAttackSamples(1920.0f);
    resetEnvelope.value.store(1.0f, std::memory_order_relaxed);
    gateEnvelope.setAttackSamples(1920.0f);
    gateEnvelope.setReleaseSamples(48000.0f);
    gateEnvelope.value.store(0.0f, std::memory_order_relaxed);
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

    // Optional: without it everything but audio prefill works.
    encoderWeights = getEdslEncoderWeightsPath();

    if (!std::filesystem::exists(encoderWeights))
        encoderWeights.clear();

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

        if (!encoderReady)
            audioEncoderReady = false;

        updatePromptsLocked(true);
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
        audioEncoderReady = false;
        updatePromptsLocked(false);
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

// `work` on the inference thread, between two frames, and its result here.
Result EDSLEngine::runTask(std::function<Result()> work)
{
    if (!loaded || !worker.joinable())
        return {false, "no model loaded"};

    {
        auto lock = std::scoped_lock {commandLock};
        task = std::move(work);
    }

    post(Command::Task);

    auto lock = std::scoped_lock {commandLock};
    task = nullptr;
    return taskResult;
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
    inferenceDevice = &device;
    auto file = std::optional<SafeTensorsFile> {};
    auto result = LoadResult {true, {}};

    // The keep-alive: one float copied into another, the smallest dispatch
    // there is.
    const auto keepAliveInterval = std::chrono::microseconds(performance.gpuKeepAliveMicroseconds);
    auto keepAlive = std::optional<CopyBlocks> {};
    auto keepAliveIn = std::optional<eacp::GPU::Buffer> {};
    auto keepAliveOut = std::optional<eacp::GPU::Buffer> {};

    resetTarget.reset();
    codecHistory.clear();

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
        inferenceDevice = nullptr;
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
                                    [&]
                                    {
                                        return pending != Command::None
                                               || resetRequested.load(std::memory_order_relaxed);
                                    });
            command = pending;
            pending = Command::None;
        }

        if (command == Command::Quit)
            break;

        if (command == Command::Start)
        {
            // Nothing reads the ring until start() returns.
            {
                auto lock = std::scoped_lock {settingsLock};
                ring.setCapacity(playback.bufferSamples);
            }

            ring.reset();
            resetRequested.store(false, std::memory_order_relaxed);
            restoreResetTarget();
            framesMade = 0;
            primeRing();
            generating = true;
            finish();
        }
        else if (command == Command::Stop)
        {
            generating = false;
            finish();
        }
        else if (command == Command::Task)
        {
            auto work = std::function<Result()> {};

            {
                auto lock = std::scoped_lock {commandLock};
                work = task;
            }

            auto outcome = Result {false, "no task"};

            try
            {
                if (work)
                    outcome = work();
            }
            catch (const std::exception& failure)
            {
                outcome = {false, failure.what()};
            }

            {
                auto lock = std::scoped_lock {commandLock};
                taskResult = outcome;
            }

            finish();
        }

        // RealtimeRunner's user reset: back to the reset target, the ring
        // emptied (render() skips what is left in it) and primed again.
        if (resetRequested.exchange(false, std::memory_order_relaxed) && generating)
        {
            restoreResetTarget();
            ring.discard();
            primeRing();
        }

        while (generating && ring.freeSpace() >= samplesPerFrame)
        {
            {
                auto lock = std::scoped_lock {commandLock};

                if (pending != Command::None)
                    break;
            }

            if (resetRequested.load(std::memory_order_relaxed))
                break;

            produceFrame();
        }
    }

    generating = false;
    source->release();
    keepAlive.reset();
    keepAliveIn.reset();
    keepAliveOut.reset();
    decoder.reset();
    file.reset();
    codecHistory.clear();
    resetTarget.reset();
    inferenceDevice = nullptr;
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

// ---- Frames (inference thread) ------------------------------------------------

FrameControls EDSLEngine::snapshotControls()
{
    auto controls = FrameControls {};
    auto frameGeneration = Generation {};

    {
        auto lock = std::scoped_lock {settingsLock};
        controls.sampling = sampling;
        controls.hasStyle = hasStyle;
        controls.style = style;
        frameGeneration = generation;
    }

    // Once per frame for every pitch, as populate_condition_tokens does.
    controls.notes = makeNoteConditions(notes, frameGeneration);
    controls.frameIndex = framesMade;
    return controls;
}

void EDSLEngine::produceFrame()
{
    const auto start = Clock::now();

    auto codes = FrameCodes {};
    float audio[samplesPerFrame * 2] = {};

    const auto controls = snapshotControls();
    const auto tokensStart = Clock::now();
    const auto made = source->nextFrame(controls, codes);
    transformerMilliseconds.store((float) millisecondsSince(tokensStart),
                                  std::memory_order_relaxed);

    if (made)
    {
        decoder->decode(codes, audio);
        codecHistory.push_back(codes);

        while ((int) codecHistory.size() > codecHistoryFrames)
            codecHistory.pop_front();
    }

    // A frame with no room is generated and dropped, as magentart's ring
    // write drops it (see primeFrames).
    ring.writeInterleaved(audio, samplesPerFrame);
    ++framesMade;

    frameMilliseconds.store((float) millisecondsSince(start), std::memory_order_relaxed);
}

void EDSLEngine::primeRing()
{
    for (auto i = 0; i < primeFrames; ++i)
        produceFrame();
}

// The codec back to where codecHistory says it was: fresh, then the history
// decoded into it and the audio thrown away.
void EDSLEngine::warmCodec()
{
    decoder->reset();

    float scratch[samplesPerFrame * 2];

    for (const auto& codes: codecHistory)
        decoder->decode(codes, scratch);
}

// magentart's reset_state: the live state from the reset target, then the
// seed rotation, if any.
void EDSLEngine::restoreResetTarget()
{
    if (resetTarget)
    {
        if (!applySnapshot(*resetTarget).ok)
            resetTarget.reset();
    }

    if (!resetTarget)
    {
        source->reset();
        decoder->reset();
        codecHistory.clear();
    }

    auto rotation = 0;

    {
        auto lock = std::scoped_lock {settingsLock};
        rotation = generation.seedRotation;
    }

    source->rotateSeed(rotation);
}

Result EDSLEngine::applySnapshot(const ContextSnapshot& snapshot)
{
    auto parsed = ParsedSnapshot {};
    auto error = std::string {};

    if (!parseSnapshot(snapshot, parsed, error))
        return {false, error};

    if (parsed.kind != source->getStateKind())
        return {false, "the context is for " + parsed.kind + ", not "
                           + source->getStateKind()};

    if (!source->loadState(parsed.state, error))
        return {false, error};

    codecHistory = std::move(parsed.history);
    warmCodec();
    return {true, {}};
}

ContextSnapshot EDSLEngine::makeSnapshot()
{
    const auto kind = source->getStateKind();
    const auto state = source->saveState();

    auto out = ContextSnapshot {};
    out.reserve(64 + kind.size() + codecHistory.size() * sizeof(FrameCodes) + state.size());
    out.insert(out.end(), std::begin(snapshotMagic), std::end(snapshotMagic));
    put(out, (std::uint32_t) kind.size());
    out.insert(out.end(), kind.begin(), kind.end());
    put(out, (std::uint32_t) codecHistory.size());

    for (const auto& codes: codecHistory)
        for (auto code: codes)
            put(out, code);

    put(out, (std::uint64_t) state.size());
    out.insert(out.end(), state.begin(), state.end());
    return out;
}

// magentart's prefill_with_token_array, and what RealtimeRunner does around
// it: teacher-force the codes, checkpoint the result as the reset target, and
// if generating, carry on from it with the ring primed again. The codec ends
// as magentart's graph leaves it: it has decoded every frame fed but the
// last, which the next frame embeds first.
Result EDSLEngine::prefillCodes(const std::vector<std::int32_t>& codes, bool maskStyle)
{
    const auto frames = (int) (codes.size() / codecLevelCount);

    auto controls = FrameControls {};

    {
        auto lock = std::scoped_lock {settingsLock};
        controls.sampling = sampling;
        controls.hasStyle = hasStyle;
        controls.style = style;
        controls.notes = makePrefillNoteConditions(generation.drumless);
    }

    controls.maskStyle = maskStyle;

    if (!source->prefill(codes, controls))
        return {false, "the token source could not prefill"};

    for (auto frame = std::max(0, frames - 1 - codecHistoryFrames); frame + 1 < frames; ++frame)
    {
        auto entry = FrameCodes {};
        std::copy_n(codes.begin() + (long) frame * codecLevelCount, codecLevelCount, entry.begin());
        codecHistory.push_back(entry);
    }

    while ((int) codecHistory.size() > codecHistoryFrames)
        codecHistory.pop_front();

    warmCodec();
    resetTarget = makeSnapshot();

    if (generating)
    {
        ring.discard();
        primeRing();
    }

    return {true, {}};
}

// ---- Prompts -----------------------------------------------------------------

bool EDSLEngine::slotHasInput(int slot) const
{
    const auto& prompt = prompts[(size_t) slot];

    if (prompt.kind == PromptKind::Audio)
        return !slots[(size_t) slot].audio.empty();

    return !prompt.text.empty();
}

// What MagentaEngine hands the runner for a slot: its text, an audio slot's
// name while it has audio, or nothing.
std::string EDSLEngine::slotSentText(int slot) const
{
    return slotHasInput(slot) ? prompts[(size_t) slot].text : std::string {};
}

// Every prompt change comes through here: the override, each slot's state,
// and a request for the prompt thread, which encodes what is new and blends.
void EDSLEngine::updatePromptsLocked(bool inputsChanged)
{
    ++promptRequest;
    promptInputsChanged = promptInputsChanged || inputsChanged;

    auto nonEmpty = 0;
    auto only = -1;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        if (!slotSentText(slot).empty())
        {
            ++nonEmpty;
            only = slot;
        }
    }

    auto tokens = StyleTokens {};

    if (nonEmpty == 1 && prompts[(size_t) only].kind == PromptKind::Text
        && parseStyleOverride(prompts[(size_t) only].text, tokens))
    {
        overrideActive = true;
        style = tokens;
        hasStyle = true;
        styleStale = false;

        for (auto slot = 0; slot < maxPrompts; ++slot)
            slots[(size_t) slot].state = slot == only ? PromptState::Ready : PromptState::None;

        promptChanged.notify_all();
        return;
    }

    overrideActive = false;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        auto& state = slots[(size_t) slot];
        const auto& prompt = prompts[(size_t) slot];

        if (!slotHasInput(slot))
        {
            state.state = PromptState::None;
            continue;
        }

        const auto isAudio = prompt.kind == PromptKind::Audio;
        const auto embedded = state.hasEmbedding
                              && (isAudio ? state.embeddedAudio == state.audioVersion
                                          : state.embeddedAudio == 0
                                                && state.embeddedText == prompt.text);

        if (embedded)
            state.state = PromptState::Ready;
        else if (state.state == PromptState::Failed && !inputsChanged)
            continue; // tried, and nothing has changed since
        else if (isAudio ? audioEncoderReady : encoderReady)
            state.state = PromptState::Encoding;
        else
            state.state = PromptState::Failed;
    }

    promptChanged.notify_all();
}

void EDSLEngine::setPrompts(const Prompts& promptsToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    auto inputsChanged = false;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        auto prompt = promptsToUse[(size_t) slot];
        auto& state = slots[(size_t) slot];
        prompt.weight = promptWeightRange.clamp(prompt.weight);

        // A slot that was audio and is now text loses its audio.
        if (prompt.kind == PromptKind::Text && !state.audio.empty())
        {
            state.audio.clear();
            inputsChanged = true;
        }

        if (prompt.kind == PromptKind::Audio && !state.audio.empty() && prompt.text.empty())
            prompt.text = prompts[(size_t) slot].text;

        const auto& previous = prompts[(size_t) slot];
        inputsChanged = inputsChanged || prompt.kind != previous.kind || prompt.text != previous.text;
        prompts[(size_t) slot] = prompt;
    }

    updatePromptsLocked(inputsChanged);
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

    updatePromptsLocked(false);
}

void EDSLEngine::setAudioPrompt(int slot, const std::string& name, const float* samples, int count)
{
    if (slot < 0 || slot >= maxPrompts)
        return;

    static auto versions = std::atomic<std::uint64_t> {0};

    const auto adding = samples != nullptr && count > 0;
    auto looped = adding ? loopToFullLength(samples, count) : std::vector<float> {};

    auto lock = std::scoped_lock {settingsLock};
    auto& prompt = prompts[(size_t) slot];
    auto& state = slots[(size_t) slot];

    if (adding)
    {
        state.audio = std::move(looped);
        state.audioVersion = ++versions;
        prompt.kind = PromptKind::Audio;
        prompt.text = name.empty() ? "audio" : name;
    }
    else
    {
        state.audio.clear();
        prompt.kind = PromptKind::Text;
        prompt.text.clear();
    }

    updatePromptsLocked(true);
}

PromptState EDSLEngine::getPromptState(int slot) const
{
    if (slot < 0 || slot >= maxPrompts)
        return PromptState::None;

    auto lock = std::scoped_lock {settingsLock};

    if (!slotHasInput(slot))
        return PromptState::None;

    const auto state = slots[(size_t) slot].state;
    return state == PromptState::Ready && styleStale ? PromptState::Encoding : state;
}

std::optional<StyleTokens> EDSLEngine::getStyleTokens() const
{
    auto lock = std::scoped_lock {settingsLock};
    return hasStyle ? std::optional<StyleTokens> {style} : std::nullopt;
}

// The prompt thread: encode what is new (fetch_musiccoca_tokens' encode
// phase, with its text cache), then blend and quantise
// (reblend_musiccoca_tokens), committing only if nothing changed meanwhile.
void EDSLEngine::runPromptEncoder(std::string resources, std::promise<std::string>* ready)
{
    // Constructed, used and destroyed here only: TFLite interpreters are not
    // thread-safe, and this thread is the only one that is slow on purpose.
    auto encoder = MusicCoCaEncoder {resources};

    if (encoder.isValid())
    {
        auto lock = std::scoped_lock {settingsLock};
        audioEncoderReady = encoder.hasAudioEncoder();
    }

    ready->set_value(encoder.isValid() ? std::string {} : encoder.error());

    if (!encoder.isValid())
        return;

    struct Job
    {
        int slot = 0;
        bool audio = false;
        std::string text;
        std::vector<float> samples;
        std::uint64_t version = 0;
        std::vector<float> embedding;
        bool ok = false;
        std::string error;
    };

    auto textCache = std::unordered_map<std::string, std::vector<float>> {};
    auto lock = std::unique_lock {settingsLock};

    while (true)
    {
        // Back here, the round for promptRequestSeen is over.
        promptRequestDone = promptRequestSeen;
        promptChanged.wait(lock, [&] { return promptQuit || promptRequest != promptRequestSeen; });

        if (promptQuit)
            return;

        const auto request = promptRequest;
        promptRequestSeen = request;
        auto fetched = promptInputsChanged;
        promptInputsChanged = false;

        if (overrideActive)
        {
            styleStale = false;
            continue;
        }

        auto jobs = std::vector<Job> {};

        for (auto slot = 0; slot < maxPrompts; ++slot)
        {
            const auto& state = slots[(size_t) slot];

            if (state.state != PromptState::Encoding)
                continue;

            auto job = Job {};
            job.slot = slot;
            job.audio = prompts[(size_t) slot].kind == PromptKind::Audio;
            job.text = prompts[(size_t) slot].text;

            if (job.audio)
            {
                job.samples = state.audio;
                job.version = state.audioVersion;
            }

            jobs.push_back(std::move(job));
        }

        // Encode with nothing held: a text encode is tens of ms, audio more.
        lock.unlock();

        for (auto& job: jobs)
        {
            job.embedding.resize((size_t) musicCoCaEmbeddingDimension);

            if (job.audio)
                job.ok = encoder.embedAudio(job.samples.data(), (int) job.samples.size(), job.embedding.data());
            else
            {
                const auto key = lowercase(job.text);

                if (auto found = textCache.find(key); found != textCache.end())
                {
                    job.embedding = found->second;
                    job.ok = true;
                }
                else if (encoder.embed(job.text, job.embedding.data()))
                {
                    textCache[key] = job.embedding;
                    job.ok = true;
                }
            }

            if (!job.ok)
                job.error = encoder.error();
        }

        lock.lock();

        for (auto& job: jobs)
        {
            auto& state = slots[(size_t) job.slot];
            const auto& prompt = prompts[(size_t) job.slot];
            const auto stillThere =
                job.audio ? prompt.kind == PromptKind::Audio && state.audioVersion == job.version
                          : prompt.kind == PromptKind::Text && prompt.text == job.text;

            if (!stillThere)
                continue; // replaced while it encoded; a newer request has it

            if (job.ok)
            {
                state.embedding = std::move(job.embedding);
                state.hasEmbedding = true;
                state.embeddedText = job.audio ? std::string {} : job.text;
                state.embeddedAudio = job.audio ? job.version : 0;
                state.state = PromptState::Ready;
                styleStale = true;
            }
            else
            {
                state.state = PromptState::Failed;
                encoderError = job.error;
            }
        }

        fetched = fetched || !jobs.empty();

        if (promptRequest != request || overrideActive)
            continue; // something changed meanwhile: look again

        // The blend: the active slots with their normalised raw weights, or
        // after an encode with none active, the first slot with an embedding.
        auto active = std::vector<std::pair<int, float>> {};

        for (auto slot = 0; slot < maxPrompts; ++slot)
        {
            const auto weight = prompts[(size_t) slot].weight;

            if (slotHasInput(slot) && slots[(size_t) slot].state == PromptState::Ready
                && weight > 0.f)
                active.emplace_back(slot, weight);
        }

        if (active.empty() && fetched)
        {
            for (auto slot = 0; slot < maxPrompts; ++slot)
            {
                if (slotHasInput(slot) && slots[(size_t) slot].state == PromptState::Ready)
                {
                    active.emplace_back(slot, 1.f);
                    break;
                }
            }
        }

        auto weightSum = 0.f;

        for (const auto& entry: active)
            weightSum += entry.second;

        if (active.empty() || weightSum < 0.0001f)
        {
            styleStale = false;
            continue; // nothing to blend: the style playing is kept
        }

        float blend[musicCoCaEmbeddingDimension] = {};

        for (const auto& [slot, weight]: active)
        {
            const auto normalised = weight / weightSum;
            const auto& embedding = slots[(size_t) slot].embedding;

            for (auto i = 0; i < musicCoCaEmbeddingDimension; ++i)
                blend[i] += normalised * embedding[(size_t) i];
        }

        lock.unlock();
        auto tokens = StyleTokens {};
        const auto quantised = encoder.quantize(blend, tokens);
        lock.lock();

        if (!quantised)
        {
            encoderError = encoder.error();
            styleStale = false;
            continue;
        }

        // Otherwise a newer request is pending and blends again (styleStale
        // stays set until it does).
        if (promptRequest == request && !overrideActive)
        {
            style = tokens;
            hasStyle = true;
            styleStale = false;
        }
    }
}

void EDSLEngine::stopPromptEncoder()
{
    if (!promptWorker.joinable())
        return;

    {
        auto lock = std::scoped_lock {settingsLock};
        promptQuit = true;
        promptChanged.notify_all();
    }

    promptWorker.join();

    auto lock = std::scoped_lock {settingsLock};
    promptQuit = false;
    promptRequestSeen = promptRequestDone = promptRequest;
    styleStale = false;
}

bool EDSLEngine::arePromptsSettled() const
{
    auto lock = std::scoped_lock {settingsLock};

    if (!encoderReady)
        return true;

    if (promptRequestDone != promptRequest)
        return false;

    for (const auto& slot: slots)
        if (slot.state == PromptState::Encoding)
            return false;

    return true;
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

// ---- Sampling, generation, notes, playback ------------------------------------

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
    const auto conditions = source->usesStyle();
    const auto context = source->hasContext();

    {
        auto lock = std::scoped_lock {settingsLock};
        capabilities.textPrompts = encoderReady;
        capabilities.multiplePrompts = encoderReady;
        capabilities.liveReweighting = encoderReady;
        capabilities.perPromptState = encoderReady;
        capabilities.audioPrompts = encoderReady && audioEncoderReady;
    }

    capabilities.temperature = conditions;
    capabilities.topK = conditions;
    capabilities.styleGuidance = conditions;
    capabilities.noteGuidance = conditions;
    capabilities.drumGuidance = conditions;

    capabilities.midiNotes = conditions;
    capabilities.unmaskWidth = conditions;
    capabilities.drumless = conditions;
    capabilities.onsetMode = conditions;
    capabilities.seedRotation = context;

    capabilities.volume = true;
    capabilities.midiGate = true;
    capabilities.bufferSize = true;

    capabilities.reset = true;
    capabilities.resetToFactory = context;
    capabilities.contextSnapshots = context;
    capabilities.silentPrefill = context;
    capabilities.audioPrefill = context && loaded && !encoderWeights.empty();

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

// Lock-free: the tracker's latches and the gate's count, as RealtimeRunner
// keeps them.
void EDSLEngine::noteOn(int note) noexcept
{
    if (note < 0 || note >= midiNoteCount)
        return;

    notes.noteOn(note);

    if (!held[(size_t) note].exchange(true, std::memory_order_relaxed))
        heldCount.fetch_add(1, std::memory_order_relaxed);
}

void EDSLEngine::noteOff(int note) noexcept
{
    if (note < 0 || note >= midiNoteCount)
        return;

    notes.noteOff(note);

    if (held[(size_t) note].exchange(false, std::memory_order_relaxed))
        heldCount.fetch_sub(1, std::memory_order_relaxed);
}

void EDSLEngine::setPlayback(const Playback& playbackToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    playback = clamped(playbackToUse);
    volumeDecibels.store(playback.volumeDecibels, std::memory_order_relaxed);
    muted.store(playback.mute, std::memory_order_relaxed);
    midiGate.store(playback.midiGate, std::memory_order_relaxed);
}

Playback EDSLEngine::getPlayback() const
{
    auto lock = std::scoped_lock {settingsLock};
    return playback;
}

// ---- Context -------------------------------------------------------------------

// RealtimeRunner::trigger_reset: the fade starts over now, the reset happens
// at the inference thread's next look. Stopped, start() resets anyway.
void EDSLEngine::reset()
{
    if (!loaded || !running)
        return;

    resetEnvelope.value.store(0.0f, std::memory_order_relaxed);
    resetRequested.store(true, std::memory_order_relaxed);
    commandChanged.notify_all();
}

void EDSLEngine::resetToFactory()
{
    if (!loaded)
        return;

    runTask(
        [this]
        {
            resetTarget.reset();

            if (generating)
            {
                restoreResetTarget();
                ring.discard();
                primeRing();
            }

            return Result {true, {}};
        });
}

// The live state; like RealtimeRunner::save_state, it becomes the reset target
// too.
std::optional<ContextSnapshot> EDSLEngine::saveContext()
{
    if (!loaded || !source->hasContext())
        return std::nullopt;

    auto snapshot = ContextSnapshot {};
    const auto result = runTask(
        [this, &snapshot]
        {
            snapshot = makeSnapshot();
            resetTarget = snapshot;
            return Result {true, {}};
        });

    if (!result.ok)
        return std::nullopt;

    return snapshot;
}

Result EDSLEngine::loadContext(const ContextSnapshot& snapshot)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (!source->hasContext())
        return {false, "this engine's token source has no context to load"};

    if (snapshot.empty())
        return {false, "the context is empty"};

    auto parsed = ParsedSnapshot {};
    auto error = std::string {};

    if (!parseSnapshot(snapshot, parsed, error))
        return {false, error};

    return runTask(
        [this, &snapshot]
        {
            auto result = applySnapshot(snapshot);

            if (!result.ok)
                return result;

            resetTarget = snapshot;

            auto rotation = 0;

            {
                auto lock = std::scoped_lock {settingsLock};
                rotation = generation.seedRotation;
            }

            source->rotateSeed(rotation);

            if (generating)
            {
                ring.discard();
                primeRing();
            }

            return result;
        });
}

// magentart's prefill_silence: from the reset target, the cached silent codes
// teacher-forced for `frames` frames with the style masked.
Result EDSLEngine::prefillSilence(int frames)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (!source->hasContext())
        return {false, "this engine's token source cannot be prefilled"};

    if (frames <= 0)
        return {false, "nothing to prefill"};

    auto codes = std::vector<std::int32_t>((size_t) frames * codecLevelCount);

    for (auto frame = 0; frame < frames; ++frame)
        std::copy(silentCodes.begin(),
                  silentCodes.end(),
                  codes.begin() + (long) frame * codecLevelCount);

    return runTask(
        [this, &codes]
        {
            restoreResetTarget();
            return prefillCodes(codes, true);
        });
}

// magentart's prefill_state, as RealtimeRunner calls it: the clip's whole
// frames (at most 28 s; the encoder's input past them is silence, as the
// graph's zero padding is) encoded, the first and last prefillTrimFrames
// frames of codes dropped, and the rest teacher-forced from the current
// state — no reset first, the style kept (mask_musiccoca_during_prefill
// false). The encoder lives on the inference thread for this call only.
Result EDSLEngine::prefillAudio(const float* interleavedStereo, int frames)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (!source->hasContext())
        return {false, "this engine's token source cannot be prefilled"};

    if (encoderWeights.empty())
        return {false, "audio prefill needs the SpectroStream encoder's weights at "
                           + getEdslEncoderWeightsPath()
                           + " (Tools/Reference/export_weights.py writes them)"};

    if (interleavedStereo == nullptr || frames <= 0)
        return {false, "no audio to prefill from"};

    const auto codecFrames = std::min(frames, prefillMaxSamples) / engineFrameSamples;

    if (codecFrames <= 2 * prefillTrimFrames)
        return {false, "audio prefill needs more than 2 s of audio"};

    const auto audio = std::span<const float> {
        interleavedStereo, (size_t) codecFrames * engineFrameSamples * 2};

    return runTask(
        [this, audio, codecFrames]
        {
            auto codes = std::vector<std::int32_t> {};

            {
                auto file = SafeTensorsFile {encoderWeights};

                if (!file.isValid())
                    return Result {false, file.error()};

                auto encoder = SpectroStreamEncoder {file, *inferenceDevice};
                codes = encoder.encode(audio, codecFrames);
            }

            const auto first = codes.begin() + (long) prefillTrimFrames * codecLevelCount;
            const auto last = codes.end() - (long) prefillTrimFrames * codecLevelCount;
            return prefillCodes({first, last}, false);
        });
}

void EDSLEngine::resetUnderruns()
{
    underruns.store(0, std::memory_order_relaxed);
}

// ---- Audio ---------------------------------------------------------------------

// Lock-free: the ring's atomics, a copy, and RealtimeRunner::read_audio_stereo's
// output stage, operation for operation. Stopped, there is nothing generating,
// so an empty ring is silence rather than an underrun.
bool EDSLEngine::render(float* left, float* right, int count) noexcept
{
    if (!running.load(std::memory_order_acquire))
    {
        std::fill(left, left + count, 0.f);
        std::fill(right, right + count, 0.f);
        return true;
    }

    const auto got = ring.read(left, right, count);

    std::fill(left + got, left + count, 0.f);
    std::fill(right + got, right + count, 0.f);

    const auto complete = got == count;

    if (!complete)
        underruns.fetch_add(1, std::memory_order_relaxed);

    const auto isMuted = muted.load(std::memory_order_relaxed);
    const auto decibels = volumeDecibels.load(std::memory_order_relaxed);
    const auto targetGain = isMuted ? 0.0f : std::pow(10.0f, decibels / 20.0f);

    // One-pole smoothing with a 10 ms time constant at 48 kHz.
    constexpr float timeConstant = 0.01f;
    constexpr float sampleRate = 48000.0f;
    const float alpha = 1.0f - std::exp(-1.0f / (timeConstant * sampleRate));
    const float oneMinusAlpha = 1.0f - alpha;

    const auto gate = midiGate.load(std::memory_order_relaxed);
    const auto gateTarget = heldCount.load(std::memory_order_relaxed) > 0 ? 1.0f : 0.0f;

    for (auto i = 0; i < count; ++i)
    {
        smoothedGain = oneMinusAlpha * smoothedGain + alpha * targetGain;

        auto envelope = resetEnvelope.tick(1.0f);

        if (gate)
            envelope *= gateEnvelope.tick(gateTarget);

        left[i] *= smoothedGain * envelope;
        right[i] *= smoothedGain * envelope;
    }

    return complete;
}

EngineMetrics EDSLEngine::getMetrics() const
{
    auto metrics = EngineMetrics {};
    metrics.frameMilliseconds = frameMilliseconds.load(std::memory_order_relaxed);
    metrics.transformerMilliseconds = transformerMilliseconds.load(std::memory_order_relaxed);
    metrics.bufferedSamples = ring.available();
    metrics.bufferCapacity = ring.capacity();
    metrics.underruns = underruns.load(std::memory_order_relaxed);
    return metrics;
}
} // namespace MRT::EDSL
