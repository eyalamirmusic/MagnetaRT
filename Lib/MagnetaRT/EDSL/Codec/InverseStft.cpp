#include "InverseStft.h"

#include <cmath>
#include <numbers>
#include <vector>

namespace MRT::EDSL
{
void InverseStftFrames::define()
{
    auto position = threadPosition();
    auto sample = position.x;
    auto firstRow = position.y * (unsigned) rowsPerThread;

    // The rows of this block, clamped onto the last real one: a row past the
    // shape reads valid memory, accumulates nonsense and is never stored.
    auto bases = std::vector<UInt>();
    auto sums = privateArray<Float, rowsPerThread>();

    for (auto j = 0; j < rowsPerThread; ++j)
    {
        auto row = min(firstRow + (unsigned) j, rowCount - 1u);
        auto frame = row / channels;
        auto channel = row % channels;

        bases.push_back(frame * binCount * inputPixelStride + channel * 2u);
    }

    auto bin = var(0u);

    loop(bin.get() < binCount,
         [&]
         {
             auto real = basis[(bin.get() * 2u) * frameLength + sample];
             auto imaginary = basis[(bin.get() * 2u + 1u) * frameLength + sample];
             auto offset = bin.get() * inputPixelStride;

             for (auto j = 0; j < rowsPerThread; ++j)
             {
                 auto at = bases[(std::size_t) j] + offset;
                 sums.set(j, sums[j] + input[at] * real + input[at + 1u] * imaginary);
             }

             bin += 1u;
         });

    for (auto j = 0; j < rowsPerThread; ++j)
    {
        auto row = firstRow + (unsigned) j;

        ifThen(row < rowCount,
               [&] { write(frames, row * frameLength + sample, sums[j]); });
    }
}

void InverseStftFrames::setShape(int binCountToUse,
                                 int channelCount,
                                 int frameLengthToUse,
                                 int inputPixelStrideToUse)
{
    binCount = (unsigned) binCountToUse;
    channels = (unsigned) channelCount;
    frameLength = (unsigned) frameLengthToUse;
    inputPixelStride = (unsigned) (inputPixelStrideToUse > 0 ? inputPixelStrideToUse
                                                             : 2 * channelCount);
}

InverseStftFrames::Grid InverseStftFrames::gridFor(int frameCount) const
{
    auto rows = frameCount * (int) channels.value;
    return {(int) frameLength.value, (rows + rowsPerThread - 1) / rowsPerThread};
}

void InverseStftFrames::dispatch(ComputePass& pass, int frameCount)
{
    rowCount = (unsigned) (frameCount * (int) channels.value);
    auto grid = gridFor(frameCount);

    if (grid.width > 0 && grid.height > 0)
        pass.dispatch(*this, grid.width, grid.height);
}

void OverlapAdd::define()
{
    auto position = threadPosition();
    auto at = position.x;
    auto channel = position.y;

    auto tail = frameLength - frameStep;
    auto emitted = frameCount * frameStep;

    auto sum = var(select(at < tail, stateIn[min(at, tail - 1u) * channels + channel], 0.f));

    // Frames q with q * H <= at < q * H + L: from the first whose end is past
    // at, to the last that has started, and none past the call's own frames.
    auto first = select(at >= frameLength, (at - frameLength) / frameStep + 1u, unsignedInteger(0u));
    auto last = min(at / frameStep + 1u, frameCount);
    auto frame = var(first);

    loop(frame.get() < last,
         [&]
         {
             auto offset = at - frame.get() * frameStep;
             sum += frames[(frame.get() * channels + channel) * frameLength + offset];
             frame += 1u;
         });

    ifThen(at < emitted,
           [&]
           {
               // The int16 path, step by step as SpectroStreamDecoder::toInt16
               // does it on the CPU: v = 32767.5 * clip(0.5 * sum) - 0.5, then
               // round half to even (floor(v + 0.5), one less on an exact tie
               // that landed odd), then / 32768.
               auto half = var(clamp(sum.get() * 0.5f, -1.f, 1.f));
               auto scaled = var(half.get() * 32767.5f);
               auto shifted = var(scaled.get() - 0.5f);
               auto rounded = var(floor(shifted.get() + 0.5f));
               auto tie = (rounded.get() - shifted.get()) == 0.5f;
               auto odd = (rounded.get() - 2.f * floor(rounded.get() * 0.5f)) == 1.f;
               auto even = select(tie && odd, rounded.get() - 1.f, rounded.get());
               auto quantized = even * (1.f / 32768.f);

               write(output,
                     at * channels + channel,
                     select(quantizeToInt16 != 0u,
                            quantized,
                            clamp(sum.get() * outputGain, -outputLimit, outputLimit)));
           });

    ifThen(at >= emitted,
           [&] { write(stateOut, (at - emitted) * channels + channel, sum.get()); });
}

void OverlapAdd::setShape(int frameCountToUse,
                          int channelCount,
                          int frameLengthToUse,
                          int frameStepToUse)
{
    frameCount = (unsigned) frameCountToUse;
    channels = (unsigned) channelCount;
    frameLength = (unsigned) frameLengthToUse;
    frameStep = (unsigned) frameStepToUse;
}

OverlapAdd::Grid OverlapAdd::grid() const
{
    auto positions = (int) (frameCount.value * frameStep.value + frameLength.value
                            - frameStep.value);
    return {positions, (int) channels.value};
}

void OverlapAdd::dispatch(ComputePass& pass)
{
    auto size = grid();

    if (size.width > 0 && size.height > 0)
        pass.dispatch(*this, size.width, size.height);
}

Vector<float> hannWindow(int length, bool periodic)
{
    auto window = Vector<float>();
    window.resize(length);

    if (length == 1)
        window[0] = 1.f;

    if (length <= 1)
        return window;

    auto denominator = (double) (length + (periodic ? 1 : 0) - 1);

    for (auto n = 0; n < length; ++n)
        window[n] = (float) (0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / denominator));

    return window;
}

Vector<float> inverseStftWindow(int frameLength, int frameStep)
{
    auto forward = hannWindow(frameLength);
    auto window = Vector<float>();
    window.resize(frameLength);

    for (auto n = 0; n < frameLength; ++n)
    {
        // The squares of every frame-step-shifted copy of the window that
        // covers sample n: denom[n] = sum_j w[(n mod H) + j*H]^2.
        auto denominator = 0.0;

        for (auto i = n % frameStep; i < frameLength; i += frameStep)
            denominator += (double) forward[i] * forward[i];

        window[n] = denominator == 0.0 ? 0.f : (float) (forward[n] / denominator);
    }

    return window;
}

Vector<float> inverseStftBasis(int fftLength,
                               int frameLength,
                               int binCount,
                               int firstBin,
                               const Vector<float>& window)
{
    auto basis = Vector<float>();
    basis.resize(2 * binCount * frameLength);

    auto nyquist = fftLength / 2;
    auto evenLength = fftLength % 2 == 0;

    for (auto k = 0; k < binCount; ++k)
    {
        auto bin = firstBin + k;
        auto edge = bin == 0 || (evenLength && bin == nyquist);
        auto gain = (edge ? 1.0 : 2.0) / fftLength;

        for (auto n = 0; n < frameLength; ++n)
        {
            auto real = 0.0;
            auto imaginary = 0.0;

            if (n < fftLength && bin <= nyquist)
            {
                // The angle reduced exactly in integers first, so it stays
                // accurate at the top of the band.
                auto phase = (long long) bin * n % fftLength;
                auto angle = 2.0 * std::numbers::pi * (double) phase / fftLength;

                real = window[n] * gain * std::cos(angle);
                imaginary = edge ? 0.0 : -window[n] * gain * std::sin(angle);
            }

            basis[(2 * k) * frameLength + n] = (float) real;
            basis[(2 * k + 1) * frameLength + n] = (float) imaginary;
        }
    }

    return basis;
}
} // namespace MRT::EDSL
