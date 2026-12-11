#pragma once

#include "FrameTokenSource.h"
#include "NoteConditioning.h"
#include "StereoRing.h"

#include <MagnetaRT/Core/Common.h>
#include <MagnetaRT/Engine/Engine.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

namespace MRT::EDSL
{
class SpectroStreamDecoder;

// Where Tools/Reference writes the EDSL port's files:
// $MAGENTA_HOME/magenta-rt-v3/edsl.
std::string getEdslDirectory();

// The weights a ModelPaths names for this backend: paths.model itself when it
// is a .safetensors file, otherwise the default
// <edsl>/mrt2_small_weights.safetensors (paths.model is usually the .mlxfn
// folder the Magenta backend wants, which this one has no use for).
std::string findEdslWeights(const ModelPaths& paths);

// The SpectroStream encoder's weights audio prefill runs on:
// $MAGNETA_EDSL_ENCODER, else <edsl>/spectrostream_encoder.safetensors
// (Tools/Reference/export_weights.py writes it).
std::string getEdslEncoderWeightsPath();

// The recorded tokens ReplayTokenSource plays by default:
// <edsl>/reference/codec_reference.safetensors, or $MAGNETA_EDSL_CODES.
std::string getDefaultReplayCodesPath();

// What EDSLEngine() generates with: a DepthformerTokenSource, or with
// MAGNETA_EDSL_SOURCE=replay a ReplayTokenSource.
OwningPointer<FrameTokenSource> makeDefaultTokenSource();

// The SpectroStream codes magentart's prefill_silence feeds: the encoder's
// steady-state tokens for silence (spectrostream_encoder.mlxfn on zeros, its
// middle frame; the first 12 of its levels, which SpectroStreamEncoder gives
// too). magentart computes them once with its encoder; they are a constant of
// the codec, so the EDSL engine has them built in and needs no encoder for a
// silent prefill.
inline constexpr FrameCodes silentCodes {681, 886, 404, 457, 991, 119, 1023, 35, 48, 121, 200, 6};

// Magenta RealTime on eacp's GPU DSL: a FrameTokenSource for the tokens (the
// Depthformer LM, or a stand-in) and SpectroStreamDecoder for the audio.
//
// The Engine contract, the way MagentaEngine's RealtimeRunner keeps it:
//
// - An inference thread, started by load() and ended by unload(), owns its
//   own eacp::GPU::Device and everything on it — the weights' buffers, the
//   decoder, the source's GPU state — so it never queues behind the main
//   thread's GPU work and nothing GPU-side is shared between threads. It makes
//   a 1920-sample frame (tokens, then one command buffer of decode) whenever
//   the ring has room for one, which paces it at 25 Hz once the ring is full.
// - render() is the audio thread's: it copies out of a lock-free SPSC ring
//   (StereoRing) and applies RealtimeRunner::read_audio_stereo's output stage
//   (volume and mute smoothed over 10 ms, the reset fade-in, the MIDI gate
//   envelope), never locking or allocating.
// - load/start/stop/unload and the blocking context calls are the
//   controller thread's: the inference thread carries each out between two
//   frames and the caller waits. Setters are safe from any thread and are
//   picked up by the next frame; noteOn/noteOff are lock-free.
//
// Prompts: six slots, text or audio, blended as magentart's MLXEngine blends
// them (fetch_musiccoca_tokens, reblend_musiccoca_tokens): every slot with
// text or audio has its MusicCoCa embedding cached (text through
// MusicCoCaEncoder, audio through its audio tower), the active slots' are
// averaged with their normalised raw weights, and the average is quantised
// with the pretrained vector quantizer into the 12 style tokens. That runs on
// a prompt thread of its own, started by load(); the inference thread only
// copies the finished tokens at the top of a frame, so encoding never holds up
// generation and the previous style plays on until the new one is ready. New
// weights re-blend the cached embeddings without encoding again. With no
// active slot the style playing is kept (after an encode, the first slot that
// has an embedding plays, as magentart's fallback does). A single non-empty
// slot of the form "musiccoca:t0,t1,...,t11" is taken as the 12 tokens
// directly (the override magentart accepts) and is Ready at once. Where the
// encoder is not built or its assets did not load, any other text is Failed.
//
// Context: the reset target is the factory state or a snapshot (the last
// prefill, loaded or saved context), as magentart's transformer_initial_state_.
// Audio prefill is magentart's prefill_state: the clip (whole frames, at most
// 28 s) through SpectroStreamEncoder, the first and last second of codes
// dropped, the rest teacher-forced from the current state with the style
// kept. The encoder is built on the inference thread for the call and freed
// after it; it needs getEdslEncoderWeightsPath(), and without that file
// audio prefill is reported unavailable.
// A snapshot is this engine's own format: the source's state (the
// Depthformer's KV rings, previous frame, step count and noise generator) and
// the last codecHistoryFrames frames of codes the decoder played, which are
// decoded again on restore so the codec's streaming state comes back exactly.
class EDSLEngine final : public Engine
{
public:
    // makeDefaultTokenSource(): the Depthformer (DepthformerTokenSource), or
    // with MAGNETA_EDSL_SOURCE=replay, ReplayTokenSource over
    // getDefaultReplayCodesPath().
    EDSLEngine();
    explicit EDSLEngine(OwningPointer<FrameTokenSource> source);
    ~EDSLEngine() override;

    EDSLEngine(const EDSLEngine&) = delete;
    EDSLEngine& operator=(const EDSLEngine&) = delete;

    std::string getName() const override;

    LoadResult load(const ModelPaths& paths) override;
    void unload() override;
    bool isLoaded() const override;

    void start() override;
    void stop() override;
    bool isRunning() const override;

    Capabilities getCapabilities() const override;

    void setPrompts(const Prompts& prompts) override;
    Prompts getPrompts() const override;
    void setPromptWeights(const PromptWeights& weights) override;
    void setAudioPrompt(int slot,
                        const std::string& name,
                        const float* samples,
                        int count) override;
    PromptState getPromptState(int slot) const override;
    using Engine::getPromptState;

    void setSampling(const Sampling& sampling) override;
    Sampling getSampling() const override;

    void setGeneration(const Generation& generation) override;
    Generation getGeneration() const override;
    void noteOn(int note) noexcept override;
    void noteOff(int note) noexcept override;

    void setPlayback(const Playback& playback) override;
    Playback getPlayback() const override;

    void reset() override;
    void resetToFactory() override;
    std::optional<ContextSnapshot> saveContext() override;
    Result loadContext(const ContextSnapshot& snapshot) override;
    Result prefillSilence(int frames = defaultSilentPrefillFrames) override;
    Result prefillAudio(const float* interleavedStereo, int frames) override;

    bool render(float* left, float* right, int count) noexcept override;

    EngineMetrics getMetrics() const override;
    void resetUnderruns() override;

    // How hard the inference thread holds on to the machine. Read by load();
    // set before it. The environment overrides each field, for experiments
    // with tools that only see the Engine interface: MAGNETA_EDSL_QOS=0|1,
    // MAGNETA_EDSL_KEEPALIVE_US=<microseconds, 0 = off>.
    struct Performance
    {
        // macOS: the inference thread at QOS_CLASS_USER_INTERACTIVE, so the
        // scheduler keeps it on a performance core. Costs nothing measurable.
        bool interactiveThread = true;

        // While the ring is full, a one-element dispatch every this many
        // microseconds so the GPU does not clock down between 40 ms frames
        // (magentart does the same, every 200 us). Costs power: the GPU never
        // idles. 0 turns it off.
        int gpuKeepAliveMicroseconds = 0;
    };

    void setPerformance(const Performance& performance);
    Performance getPerformance() const;

    // Whether text prompts can be encoded: the encoder is built and its
    // assets loaded with the last load(). Why not, when they cannot.
    bool canEncodePrompts() const;
    std::string getPromptEncoderError() const;

    // The 12 style tokens the next frame conditions on, if any prompt has
    // given some yet (else the source's default plays).
    std::optional<StyleTokens> getStyleTokens() const;

    // Whether the prompt thread has caught up with every prompt change so far
    // (encoded, blended, and the tokens in place, or nothing to do). True when
    // nothing can encode. For tests and tools that wait on a re-blend, which
    // may leave the tokens as they were.
    bool arePromptsSettled() const;

    // magentart's RealtimeRunner, mirrored exactly so the two engines are
    // sample-aligned. MagentaEngine sizes the runner's ring to
    // Playback::bufferSamples (4096 by default: a whole frame plus a device
    // block); start() generates three frames into it, the first being the
    // codec's lookahead silence (as in the shipped graph). Only two 1920-
    // sample frames fit in 4096, and magentart's ring write drops a frame it
    // has no room for, so the third primed frame is generated (the LM and
    // codec state advance) but never played. Magenta's audio is frames 0, 1,
    // 3, 4, ...; this ring has the same capacity and drops the same way, so
    // the EDSL engine plays the same frames. (With 8192 all three fit; with
    // 2048 only the first.)
    static constexpr int primeFrames = 3;

    // The frames of codes a snapshot keeps for the codec: more than its
    // streaming state reaches back (EDSLCodecTests checks that decoding the
    // last this-many frames into a fresh decoder reproduces the state).
    static constexpr int codecHistoryFrames = 16;

    // What render() plays. Read by load(); set before it. The environment
    // overrides quantizeToInt16: MAGNETA_EDSL_QUANTIZE=0|1.
    struct Output
    {
        // SpectroStreamDecoder::playbackGain and playbackLimit: the level
        // magentart plays the shipped graph at (its int16 / 32768, half the
        // codec's f32), clipped at full scale as that int16 is.
        float gain = 0.5f;
        float limit = 1.f;

        // Every sample snapped to the graph's int16 / 32768, for bit-level
        // comparisons with the Magenta engine (gain is then implied). Costs
        // nothing measurable; off because it adds int16 quantisation noise.
        bool quantizeToInt16 = false;
    };

    void setOutput(const Output& output);
    Output getOutput() const;

private:
    enum class Command
    {
        None,
        Start,
        Stop,
        Task,
        Quit
    };

    // magentart's ExponentialEnvelope: an attack/release one-pole whose value
    // any thread may reset (to 0, for the fade in after a reset).
    struct Envelope
    {
        std::atomic<float> value {0.f};
        float attack = 0.f;
        float release = 0.f;

        void setAttackSamples(float samples);
        void setReleaseSamples(float samples);
        float tick(float target) noexcept;
    };

    struct PromptSlotState
    {
        PromptState state = PromptState::None;

        // The cached embedding and what it was made from: the text, or the
        // audio's version.
        bool hasEmbedding = false;
        std::string embeddedText;
        std::uint64_t embeddedAudio = 0;
        std::vector<float> embedding;

        // An audio slot's samples, looped to the full 10 s.
        std::vector<float> audio;
        std::uint64_t audioVersion = 0;
    };

    // ---- inference thread
    void runInference(std::string weightsPath, std::promise<LoadResult>* loaded);
    void post(Command command);
    Result runTask(std::function<Result()> work);
    void produceFrame();
    void primeRing();
    void restoreResetTarget();
    void warmCodec();
    Result applySnapshot(const ContextSnapshot& snapshot);
    ContextSnapshot makeSnapshot();
    Result prefillCodes(const std::vector<std::int32_t>& codes, bool maskStyle);
    FrameControls snapshotControls();

    // ---- prompts (settingsLock held where marked)
    void runPromptEncoder(std::string resources, std::promise<std::string>* ready);
    void stopPromptEncoder();
    void updatePromptsLocked(bool inputsChanged); // settingsLock held
    bool slotHasInput(int slot) const;            // settingsLock held
    std::string slotSentText(int slot) const;     // settingsLock held

    OwningPointer<FrameTokenSource> source;
    StereoRing ring;
    Performance performance;
    Output output;

    std::thread worker;
    std::mutex commandLock;
    std::condition_variable commandChanged;
    Command pending = Command::None;
    std::uint64_t commandsDone = 0;
    std::uint64_t commandsPosted = 0;
    std::function<Result()> task;
    Result taskResult;

    // Set by load(): the encoder weights, when present.
    std::string encoderWeights;

    // Inference thread only.
    eacp::GPU::Device* inferenceDevice = nullptr;
    bool generating = false;
    std::uint64_t framesMade = 0;
    std::unique_ptr<SpectroStreamDecoder> decoder;
    std::deque<FrameCodes> codecHistory;
    std::optional<ContextSnapshot> resetTarget;

    std::atomic<bool> loaded {false};
    std::atomic<bool> running {false};
    std::atomic<bool> resetRequested {false};
    std::atomic<float> frameMilliseconds {0.f};
    std::atomic<float> transformerMilliseconds {0.f};
    std::atomic<std::uint64_t> underruns {0};

    // Notes: the conditioning's latches, and the held count the gate uses.
    NoteTracker notes;
    std::array<std::atomic<bool>, midiNoteCount> held {};
    std::atomic<int> heldCount {0};

    // render()'s output stage.
    std::atomic<float> volumeDecibels {0.f};
    std::atomic<bool> muted {false};
    std::atomic<bool> midiGate {false};
    float smoothedGain = 1.f; // audio thread
    Envelope resetEnvelope, gateEnvelope;

    mutable std::mutex settingsLock;
    Prompts prompts;
    std::array<PromptSlotState, maxPrompts> slots;
    Sampling sampling;
    Generation generation;
    Playback playback;
    bool hasStyle = false;
    StyleTokens style {};
    bool overrideActive = false;
    bool encoderReady = false;
    bool audioEncoderReady = false;
    std::string encoderError;

    // The prompt thread's queue: a request number bumped by every change it
    // has to look at, and whether a text or audio input changed since it last
    // looked (magentart's fallback blend applies only then).
    std::thread promptWorker;
    std::condition_variable promptChanged;
    std::uint64_t promptRequest = 0;
    std::uint64_t promptRequestSeen = 0;
    std::uint64_t promptRequestDone = 0;
    bool promptInputsChanged = false;
    bool promptQuit = false;

    // A new embedding is in but the style it makes is not yet: the blend is
    // still being quantised. Its slots read as Encoding meanwhile, as
    // magentart's quantizer status keeps the prompt "in flight", so a caller
    // that waits for Ready does not start on the old (or no) style.
    bool styleStale = false;
};
} // namespace MRT::EDSL
