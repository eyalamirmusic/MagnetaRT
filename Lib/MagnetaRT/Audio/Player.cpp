#include "Player.h"

#include <algorithm>

namespace MRT
{
Player::Player(Engine& engineToUse)
    : engine(engineToUse)
{
}

Player::~Player()
{
    stop();
}

// The default output at the engine's rate. Core Audio may still open the
// device at another rate — one already in use by something else, a device
// that does not offer 48 kHz — which is what getStatus().rateMatches reports.
MakeASound::Error Player::start()
{
    stop();

    auto config = devices.getDefaultOutputConfig();
    config.sampleRate = engineSampleRate;

    if (config.output.has_value())
    {
        const auto available = config.output->device.outputChannels;
        config.output->nChannels = std::clamp(available, 1, engineChannels);
    }

    blocks = 0;
    underruns = 0;
    callbackSampleRate = 0;
    meter.clear();

    return devices.start(config,
                         [this](MakeASound::AudioCallbackInfo& info) { process(info); });
}

void Player::stop()
{
    devices.stop();
    meter.clear();
}

bool Player::isRunning() const
{
    return devices.isRunning();
}

StreamStatus Player::getStatus() const
{
    auto status = StreamStatus {};

    status.running = devices.isRunning();
    status.blocks = blocks;
    status.underruns = underruns;

    if (!status.running)
        return status;

    const auto fromCallback = callbackSampleRate.load();

    status.sampleRate =
        fromCallback > 0 ? fromCallback : devices.getStreamSampleRate();
    status.blockSize = devices.getStreamBlockSize();
    status.outputChannels = callbackChannels;
    status.rateMatches = status.sampleRate == 0 || status.sampleRate == engineSampleRate;

    return status;
}

Vector<MakeASound::DeviceNotification> Player::drainNotifications() const
{
    return devices.drainNotifications();
}

void Player::process(MakeASound::AudioCallbackInfo& info) noexcept
{
    callbackSampleRate.store(info.sampleRate, std::memory_order_relaxed);
    callbackChannels.store(info.numOutputs, std::memory_order_relaxed);
    blocks.fetch_add(1, std::memory_order_relaxed);

    const auto count = info.numSamples;
    auto* const* outputs = info.outputChannels;

    if (info.numOutputs >= 2)
    {
        renderInto(outputs[0], outputs[1], count);

        for (auto channel = 2; channel < info.numOutputs; ++channel)
            std::fill(outputs[channel], outputs[channel] + count, 0.f);

        return;
    }

    // Mono, or no output at all: render in pieces through the scratch, and on
    // a mono device play the two channels' average.
    for (auto start = 0; start < count; start += scratchSize)
    {
        const auto piece = std::min(scratchSize, count - start);

        renderInto(scratchLeft.data(), scratchRight.data(), piece);

        if (info.numOutputs == 1)
            for (auto i = 0; i < piece; ++i)
                outputs[0][start + i] = 0.5f * (scratchLeft[i] + scratchRight[i]);
    }
}

void Player::renderInto(float* left, float* right, int count) noexcept
{
    if (!engine.render(left, right, count))
        underruns.fetch_add(1, std::memory_order_relaxed);

    const auto rate = callbackSampleRate.load(std::memory_order_relaxed);
    meter.process(left, right, count, rate > 0 ? rate : engineSampleRate);
}
} // namespace MRT
