#include "MagentaEngine.h"

#include <MagnetaRT/Engine/ContextFiles.h>
#include <MagnetaRT/Engine/ModelFiles.h>

#include <magentart/realtime_runner.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <system_error>
#include <thread>
#include <unistd.h>

namespace MRT
{
namespace
{
namespace fs = std::filesystem;

// MLXEngine's status codes for the text encoder, the quantizer and each
// prompt slot.
constexpr auto statusInFlight = 1;
constexpr auto statusDone = 2;
constexpr auto statusFailed = 3;

bool isSlot(int slot)
{
    return slot >= 0 && slot < maxPrompts;
}

bool isNote(int note)
{
    return note >= 0 && note < midiNoteCount;
}

// Where save_state / load_state go through, since the runner only speaks
// files. One per call, in the temporary folder, removed after.
struct TemporaryContextFile
{
    TemporaryContextFile()
    {
        static auto counter = std::atomic<int> {0};

        const auto name = "MagnetaRT-context-" + std::to_string(::getpid()) + "-"
                          + std::to_string(counter++) + ".safetensors";
        path = (fs::temp_directory_path() / name).string();
    }

    ~TemporaryContextFile()
    {
        auto error = std::error_code {};
        fs::remove(path, error);
    }

    std::string path;
};

// The MRT2 app loops a short clip to fill MusicCoCa's whole 10 s.
std::vector<float> loopToFullLength(const float* samples, int count)
{
    const auto used = std::min(count, audioPromptMaxSamples);
    auto result = std::vector<float>((size_t) audioPromptMaxSamples);

    for (auto i = 0; i < audioPromptMaxSamples; ++i)
        result[(size_t) i] = samples[i % used];

    return result;
}

std::string missingEncoderMessage(const std::string& what)
{
    return what + " needs " + prefillEncoderName
           + " (SpectroStream) beside the model or in resources/spectrostream";
}

PromptState toPromptState(int status)
{
    switch (status)
    {
        case statusInFlight:
            return PromptState::Encoding;
        case statusDone:
            return PromptState::Ready;
        case statusFailed:
            return PromptState::Failed;
        default:
            return PromptState::None;
    }
}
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

Capabilities MagentaEngine::getCapabilities() const
{
    // Both prefills need the SpectroStream encoder: the silent one encodes a
    // buffer of silence once to learn the silent token.
    auto capabilities = Capabilities::all();
    capabilities.audioPrefill = loaded && prefillEncoderLoaded;
    capabilities.silentPrefill = capabilities.audioPrefill;

    return capabilities;
}

LoadResult MagentaEngine::load(const ModelPaths& paths)
{
    if (const auto missing = describeMissingFiles(paths); !missing.empty())
        return {false, missing};

    const auto modelFile = findModelFile(paths.model);

    stop();
    loaded = false;
    prefillEncoderLoaded = false;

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
    // app decides when it generates. The frames it made before the stop (with
    // no prompt yet) are dropped too: start() resets anyway, but an audio
    // prefill builds on the current context, and a fresh load's should be
    // the factory state.
    runner->stop();
    runner->reset_to_factory();

    // Optional: without it everything but audio prefill works.
    if (const auto encoder = findPrefillEncoder(paths); !encoder.empty())
    {
        try
        {
            prefillEncoderLoaded = runner->load_prefill_model(encoder.c_str(), nullptr);
        }
        catch (const std::exception&)
        {
            prefillEncoderLoaded = false;
        }
    }

    loaded = true;

    auto lock = std::scoped_lock {settingsLock};
    runner->set_buffer_size((std::size_t) playback.bufferSamples);
    applySampling();
    applyGeneration();
    applyPlayback();

    for (auto slot = 0; slot < maxPrompts; ++slot)
        applyAudioPrompt(slot);

    applyPrompts(true);

    return {true, {}};
}

void MagentaEngine::unload()
{
    stop();
    loaded = false;
    prefillEncoderLoaded = false;
    runner->unload();
}

bool MagentaEngine::isLoaded() const
{
    return loaded;
}

// The runner resets the model to its reset target, re-blends the prompts and
// primes its ring buffer with three frames before the thread starts — 120 ms
// of audio, and the time it takes to generate them. The ring's size is only
// changed here, with no thread writing it.
void MagentaEngine::start()
{
    if (!loaded || running)
        return;

    {
        auto lock = std::scoped_lock {settingsLock};
        runner->set_buffer_size((std::size_t) playback.bufferSamples);
    }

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

// ---- Prompts ---------------------------------------------------------------

void MagentaEngine::setPrompts(const Prompts& promptsToUse)
{
    auto lock = std::scoped_lock {settingsLock};

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        auto prompt = promptsToUse[(size_t) slot];
        prompt.weight = promptWeightRange.clamp(prompt.weight);

        // A slot that was audio and is now text loses its audio.
        if (prompt.kind == PromptKind::Text && hasAudio(slot))
        {
            audioPrompts[(size_t) slot].clear();
            applyAudioPrompt(slot);
        }

        if (prompt.kind == PromptKind::Audio && hasAudio(slot) && prompt.text.empty())
            prompt.text = prompts[(size_t) slot].text;

        prompts[(size_t) slot] = prompt;
    }

    applyPrompts(false);
}

Prompts MagentaEngine::getPrompts() const
{
    auto lock = std::scoped_lock {settingsLock};
    return prompts;
}

void MagentaEngine::setPromptWeights(const PromptWeights& weights)
{
    const auto value = clamped(weights);

    auto lock = std::scoped_lock {settingsLock};

    for (auto i = 0u; i < prompts.size(); ++i)
        prompts[i].weight = value[i];

    applyPrompts(false);
}

void MagentaEngine::setAudioPrompt(int slot,
                                   const std::string& name,
                                   const float* samples,
                                   int count)
{
    if (!isSlot(slot))
        return;

    const auto adding = samples != nullptr && count > 0;

    if (adding)
        waitForPromptEncoder();

    auto lock = std::scoped_lock {settingsLock};
    auto& prompt = prompts[(size_t) slot];

    if (adding)
    {
        audioPrompts[(size_t) slot] = loopToFullLength(samples, count);
        prompt.kind = PromptKind::Audio;
        prompt.text = name.empty() ? "audio" : name;
    }
    else
    {
        audioPrompts[(size_t) slot].clear();
        prompt.kind = PromptKind::Text;
        prompt.text.clear();
    }

    applyAudioPrompt(slot);
    applyPrompts(false);
}

// magentart v3.0.0 crashes (an over-read in XNNPACK, under
// encode_audio_prompt) when audio samples are queued while its worker is
// still encoding an earlier request: the MRT2 app never does that in
// practice, since its file dialog outlasts any encode. So an audio prompt
// waits for the worker to finish first.
void MagentaEngine::waitForPromptEncoder() const
{
    if (!loaded)
        return;

    const auto giveUp = std::chrono::steady_clock::now() + std::chrono::seconds(10);

    auto busy = [this]
    {
        return runner->get_text_encoder_status() == statusInFlight
               || runner->get_quantizer_status() == statusInFlight;
    };

    while (busy() && std::chrono::steady_clock::now() < giveUp)
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
}

bool MagentaEngine::hasAudio(int slot) const
{
    return !audioPrompts[(size_t) slot].empty();
}

// The slot's samples to the runner, which queues them for its MusicCoCa
// worker, or the slot back to text. Only with a model: before one, the
// runner's encoder has nothing to encode with, and load() applies them.
void MagentaEngine::applyAudioPrompt(int slot)
{
    if (!loaded)
        return;

    const auto& samples = audioPrompts[(size_t) slot];

    if (samples.empty())
    {
        runner->set_audio_prompt(slot, "");
        runner->set_audio_prompt_samples(slot, "", nullptr, 0);
        return;
    }

    runner->set_audio_prompt_samples(
        slot, prompts[(size_t) slot].text, samples.data(), samples.size());
}

// As the MRT2 app does it: texts and raw weights for all six slots (the
// runner normalises), set_text_prompts only when a text changed — it encodes
// every slot again — and set_blend_weights every time, which the inference
// thread re-blends from the cached embeddings at its next frame. An audio
// slot's text is its name; the runner encodes its samples instead. With
// nothing in any slot, the style playing is kept.
void MagentaEngine::applyPrompts(bool force)
{
    if (!loaded)
        return;

    auto texts = std::vector<std::string>((size_t) maxPrompts);
    auto weights = std::vector<float>((size_t) maxPrompts);
    auto anything = false;

    for (auto slot = 0; slot < maxPrompts; ++slot)
    {
        const auto& prompt = prompts[(size_t) slot];
        const auto isAudio = prompt.kind == PromptKind::Audio;

        if (!isAudio || hasAudio(slot))
            texts[(size_t) slot] = prompt.text;

        weights[(size_t) slot] = prompt.weight;
        anything = anything || !texts[(size_t) slot].empty();
    }

    if (!anything)
        return;

    if (force || texts != sentTexts)
    {
        sentTexts = texts;
        runner->set_text_prompts(texts, weights);
    }

    runner->set_blend_weights(weights.data(), (int) weights.size());
}

PromptState MagentaEngine::getPromptState(int slot) const
{
    if (!loaded || !isSlot(slot))
        return PromptState::None;

    {
        auto lock = std::scoped_lock {settingsLock};
        const auto& prompt = prompts[(size_t) slot];

        if (prompt.text.empty() || (prompt.kind == PromptKind::Audio && !hasAudio(slot)))
            return PromptState::None;
    }

    const auto status = runner->get_prompt_status(slot);

    if (status == statusFailed)
        return PromptState::Failed;

    // The slot statuses are written by the worker once it picks a request
    // up; until then the encoder's own status is the one that is current.
    if (runner->get_text_encoder_status() == statusInFlight)
        return PromptState::Encoding;

    return toPromptState(status);
}

// The encoder's and quantizer's statuses, which, unlike the slots', change
// the moment a request is queued, so a caller waiting for Ready never sees
// the previous prompt's.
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

// ---- Sampling, generation, notes, playback ----------------------------------

// The runner's setters are atomics on the engine, safe before a model is
// loaded and picked up by the next frame after.
void MagentaEngine::setSampling(const Sampling& samplingToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    sampling = clamped(samplingToUse);

    applySampling();
}

void MagentaEngine::applySampling()
{
    runner->set_temperature(sampling.temperature);
    runner->set_top_k(sampling.topK);
    runner->set_cfg_musiccoca(sampling.guidance);
    runner->set_cfg_notes(sampling.noteGuidance);
    runner->set_cfg_drums(sampling.drumGuidance);
}

Sampling MagentaEngine::getSampling() const
{
    auto lock = std::scoped_lock {settingsLock};
    return sampling;
}

void MagentaEngine::setGeneration(const Generation& generationToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    generation = clamped(generationToUse);

    applyGeneration();
}

void MagentaEngine::applyGeneration()
{
    runner->set_unmask_width(generation.unmaskWidth);
    runner->set_drumless(generation.drumless);
    runner->set_onset_mode((int) generation.onsetMode);
    runner->set_seed_rotation(generation.seedRotation);
}

Generation MagentaEngine::getGeneration() const
{
    auto lock = std::scoped_lock {settingsLock};
    return generation;
}

// Atomics in the runner (and in MLXEngine's piano roll): safe from a MIDI or
// audio thread, and the MIDI gate counts them.
void MagentaEngine::noteOn(int note) noexcept
{
    if (isNote(note))
        runner->set_note_on(note);
}

void MagentaEngine::noteOff(int note) noexcept
{
    if (isNote(note))
        runner->set_note_off(note);
}

void MagentaEngine::setPlayback(const Playback& playbackToUse)
{
    auto lock = std::scoped_lock {settingsLock};
    playback = clamped(playbackToUse);

    applyPlayback();
}

// Volume, mute and the gate are atomics read_audio_stereo smooths. The ring
// size waits for start(), since shrinking it under a running writer would
// let the writer overrun what the reader has not read.
void MagentaEngine::applyPlayback()
{
    runner->set_volume_db(playback.volumeDecibels);
    runner->set_mute(playback.mute);
    runner->set_midi_gate_enabled(playback.midiGate);
}

Playback MagentaEngine::getPlayback() const
{
    auto lock = std::scoped_lock {settingsLock};
    return playback;
}

// ---- Context -----------------------------------------------------------------

// While running, a rising-edge request the inference thread takes at its next
// frame, with the runner's fade in. Stopped, nothing to do: start() resets.
void MagentaEngine::reset()
{
    if (loaded && running)
        runner->trigger_reset();
}

void MagentaEngine::resetToFactory()
{
    if (loaded)
        runner->reset_to_factory();
}

std::optional<ContextSnapshot> MagentaEngine::saveContext()
{
    if (!loaded)
        return std::nullopt;

    auto file = TemporaryContextFile {};

    try
    {
        if (!runner->save_state(file.path.c_str()))
            return std::nullopt;
    }
    catch (const std::exception&)
    {
        if (running)
            runner->start();

        return std::nullopt;
    }

    return readContextFile(file.path);
}

Result MagentaEngine::loadContext(const ContextSnapshot& snapshot)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (snapshot.empty())
        return {false, "the context is empty"};

    auto file = TemporaryContextFile {};

    if (!writeContextFile(file.path, snapshot))
        return {false, "could not write " + file.path};

    // load_state stops the runner's thread and, returning, restarts it if it
    // was running; only an exception (MLX refusing the file) skips the
    // restart.
    try
    {
        if (!runner->load_state(file.path.c_str()))
            return {false, drainLogs("the context does not fit this model")};
    }
    catch (const std::exception& failure)
    {
        if (running)
            runner->start();

        return {false, drainLogs(std::string {"the context did not load: "}
                                 + failure.what())};
    }

    return {true, {}};
}

void MagentaEngine::restoreRunState(bool succeeded)
{
    if (running && !succeeded)
        runner->start();
    else if (!running && succeeded)
        runner->stop();
}

Result MagentaEngine::prefillSilence(int frames)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (frames <= 0)
        return {false, "nothing to prefill"};

    if (!prefillEncoderLoaded)
        return {false, missingEncoderMessage("silent prefill")};

    auto log = std::string {};
    auto succeeded = false;

    try
    {
        succeeded = runner->prefill_silence(
            frames, [&log](const std::string& line) { log += line + "\n"; });
    }
    catch (const std::exception& failure)
    {
        log += failure.what();
    }

    restoreRunState(succeeded);

    if (!succeeded)
        return {false, "the silent prefill failed\n" + log};

    return {true, {}};
}

Result MagentaEngine::prefillAudio(const float* interleavedStereo, int frames)
{
    if (!loaded)
        return {false, "no model loaded"};

    if (!prefillEncoderLoaded)
        return {false, missingEncoderMessage("audio prefill")};

    if (interleavedStereo == nullptr || frames <= 0)
        return {false, "no audio to prefill from"};

    const auto used = std::min(frames, prefillMaxSamples);

    if (used / engineFrameSamples <= 2 * prefillTrimFrames)
        return {false, "audio prefill needs more than 2 s of audio"};

    auto log = std::string {};
    auto succeeded = false;

    try
    {
        succeeded = runner->prefill_state(
            interleavedStereo, used, [&log](const std::string& line) { log += line + "\n"; });
    }
    catch (const std::exception& failure)
    {
        log += failure.what();
    }

    restoreRunState(succeeded);

    if (!succeeded)
        return {false, "the audio prefill failed\n" + log};

    return {true, {}};
}

// ---- Audio and metrics -------------------------------------------------------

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
    result.transformerMilliseconds = engineMetrics.transformer_ms;
    result.bufferedSamples = (int) engineMetrics.buffer_available;
    result.bufferCapacity = (int) runner->get_buffer_size();
    result.underruns = engineMetrics.dropped_frames;

    return result;
}

void MagentaEngine::resetUnderruns()
{
    runner->reset_dropped_frames();
}

std::string MagentaEngine::drainLogs(const std::string& headline)
{
    auto message = headline;

    for (const auto& line: runner->get_logs())
        message += "\n" + line;

    return message;
}
} // namespace MRT
