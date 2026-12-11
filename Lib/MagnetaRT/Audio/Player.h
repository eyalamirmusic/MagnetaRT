#pragma once

#include "LevelMeter.h"

#include <MagnetaRT/Engine/Engine.h>
#include <MagnetaRT/Core/Common.h>

#include <MakeASound/MakeASound.h>

#include <array>
#include <atomic>
#include <cstdint>

namespace MRT
{
// What the open stream actually is, which is not always what was asked for.
struct StreamStatus
{
    bool running = false;

    // From the device, after it opened: getStreamSampleRate() and the rate the
    // callback was last handed.
    int sampleRate = 0;
    int blockSize = 0;
    int outputChannels = 0;

    // The engine renders engineSampleRate and nothing converts it, so a device
    // at any other rate plays the music at the wrong speed and pitch.
    bool rateMatches = true;

    std::uint64_t blocks = 0;
    std::uint64_t underruns = 0;
};

// The default output device, at 48 kHz stereo, pulling from an Engine.
//
// The device callback is the whole of the audio thread's work: it hands the
// engine the output's own channel pointers and the engine copies out of its
// lock-free buffer straight into them. Nothing in it locks or allocates.
//
// Controller thread for everything but the callback. Start the engine before
// start() and stop it after stop() — see Engine.
class Player
{
public:
    explicit Player(Engine& engineToUse);
    ~Player();

    Player(const Player&) = delete;
    Player& operator=(const Player&) = delete;

    MakeASound::Error start();
    void stop();
    bool isRunning() const;

    StreamStatus getStatus() const;

    // Device events since the last call, for a UI timer.
    Vector<MakeASound::DeviceNotification> drainNotifications() const;

    // What the engine rendered, measured in the callback: peaks since the
    // last call and a smoothed RMS (see LevelMeter). Any thread, lock-free;
    // one reader, a UI timer. Silence once the stream stops.
    StereoLevels readLevels() { return meter.readLevels(); }

    MakeASound::DeviceManager& getDeviceManager() { return devices; }

private:
    void process(MakeASound::AudioCallbackInfo& info) noexcept;
    void renderInto(float* left, float* right, int count) noexcept;

    Engine& engine;
    MakeASound::DeviceManager devices;

    std::atomic<int> callbackSampleRate {0};
    std::atomic<int> callbackChannels {0};
    std::atomic<std::uint64_t> blocks {0};
    std::atomic<std::uint64_t> underruns {0};

    LevelMeter meter;

    // Where the channel the device does not have is rendered on a mono output,
    // and the whole of it on an output with none: the engine always renders two.
    static constexpr int scratchSize = 1024;
    std::array<float, scratchSize> scratchLeft {};
    std::array<float, scratchSize> scratchRight {};
};
} // namespace MRT
