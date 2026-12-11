#pragma once

#include "FrameTokenSource.h"
#include "StereoRing.h"

#include <MagnetaRT/Core/Common.h>
#include <MagnetaRT/Engine/Engine.h>

#include <atomic>
#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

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

// The recorded tokens ReplayTokenSource plays by default:
// <edsl>/reference/codec_reference.safetensors, or $MAGNETA_EDSL_CODES.
std::string getDefaultReplayCodesPath();

// What EDSLEngine() generates with: a DepthformerTokenSource, or with
// MAGNETA_EDSL_SOURCE=replay a ReplayTokenSource.
OwningPointer<FrameTokenSource> makeDefaultTokenSource();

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
//   (StereoRing) and never locks or allocates.
// - load/start/stop/unload are the controller thread's and block until the
//   inference thread has done them; setters are safe from any thread and are
//   picked up by the next frame.
//
// Prompts: a text prompt is encoded by MusicCoCaEncoder (paths.resources)
// on a prompt thread of its own, started by load(); the inference thread only
// ever copies the finished 12 tokens, under the settings lock, at the top of a
// frame, so encoding never holds up generation and the previous style plays
// on until the new one is ready. A prompt of the form
// "musiccoca:t0,t1,...,t11" is taken as the 12 tokens directly (the override
// magentart accepts) and is Ready at once. Where the encoder is not built or
// its assets did not load, any other text is Failed; the empty prompt is None.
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

    void setPrompt(const std::string& text) override;
    PromptState getPromptState() const override;

    // Not yet the full Engine surface (getCapabilities() says what is): one
    // style at a time. setPrompts() plays the heaviest active text slot
    // through setPrompt(), and re-weighting can only change which slot that
    // is; audio prompts are ignored.
    void setPrompts(const Prompts& prompts) override;
    Prompts getPrompts() const override;
    void setPromptWeights(const PromptWeights& weights) override;
    void setAudioPrompt(int slot,
                        const std::string& name,
                        const float* samples,
                        int count) override;
    PromptState getPromptState(int slot) const override;

    // All five fields kept; temperature, top-k and the three guidance scales
    // all reach the Depthformer.
    void setSampling(const Sampling& sampling) override;
    Sampling getSampling() const override;

    // Kept and reported back, not yet applied.
    void setGeneration(const Generation& generation) override;
    Generation getGeneration() const override;
    void noteOn(int note) noexcept override;
    void noteOff(int note) noexcept override;

    // Kept and reported back (with the ring's fixed size), not yet applied.
    void setPlayback(const Playback& playback) override;
    Playback getPlayback() const override;

    // Not yet: reset and resetToFactory do nothing, and the rest report that.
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

    // magentart's RealtimeRunner, mirrored exactly so the two engines are
    // sample-aligned. MagentaEngine caps the runner's ring at 4096 samples (a
    // whole frame plus a device block); start() generates three frames into
    // it, the first being the codec's lookahead silence (as in the shipped
    // graph). Only two 1920-sample frames fit in 4096, and magentart's ring
    // write drops a frame it has no room for, so the third primed frame is
    // generated (the LM and codec state advance) but never played. Magenta's
    // audio is frames 0, 1, 3, 4, ...; this ring has the same capacity and
    // drops the same way, so the EDSL engine plays the same frames.
    static constexpr int ringSamples = 4096;
    static constexpr int primeFrames = 3;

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
        Quit
    };

    void runInference(std::string weightsPath, std::promise<LoadResult>* loaded);
    void runPromptEncoder(std::string resources, std::promise<std::string>* ready);
    void stopPromptEncoder();
    void applyPromptLocked(); // settingsLock held
    void post(Command command);
    void produceFrame(SpectroStreamDecoder& decoder);
    FrameControls snapshotControls();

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
    bool generating = false; // inference thread only
    std::uint64_t framesMade = 0; // inference thread only

    std::atomic<bool> loaded {false};
    std::atomic<bool> running {false};
    std::atomic<float> frameMilliseconds {0.f};
    std::atomic<std::uint64_t> underruns {0};

    void choosePromptLocked(); // settingsLock held

    mutable std::mutex settingsLock;
    std::string prompt;
    Prompts prompts;
    int promptSlot = -1; // the slot `prompt` came from, or -1
    Sampling sampling;
    Generation generation;
    Playback playback;
    PromptState promptState = PromptState::None;
    bool hasStyle = false;
    StyleTokens style {};

    // Bumped by every setPrompt(), so a slow encode of a prompt since replaced
    // is dropped rather than applied.
    std::uint64_t promptGeneration = 0;
    bool encoderReady = false;
    std::string encoderError;

    // The prompt thread's queue: only the latest request matters.
    std::thread promptWorker;
    std::mutex promptLock;
    std::condition_variable promptChanged;
    bool promptRequested = false;
    bool promptQuit = false;
    std::string requestedText;
    std::uint64_t requestedGeneration = 0;
};
} // namespace MRT::EDSL
