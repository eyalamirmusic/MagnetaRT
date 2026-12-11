#include "CodecTestSupport.h"

#include <complex>
#include <numbers>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;
using namespace MRT::EDSL::CodecTests;

namespace
{
// mrt2's SpectroStream STFT: 48 kHz, 960-sample frames every 480, 960-point
// FFT, 480 bins kept (DC through 479, Nyquist dropped), stereo.
constexpr auto fftLength = 960;
constexpr auto frameLength = 960;
constexpr auto frameStep = 480;
constexpr auto binCount = 480;
constexpr auto channels = 2;

// inverse_stft_window_fn step by step, the way mlx/signal.py:103-131 writes it
// (pad, reshape to [overlaps, step], sum the squares over overlaps, tile, cut),
// in double: an independent spelling of what inverseStftWindow computes.
Vector<double> referenceWindow(int length, int step)
{
    auto forward = zeroesDouble(length);

    for (auto n = 0; n < length; ++n)
        forward[n] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / length);

    auto overlaps = (length + step - 1) / step;
    auto padded = zeroesDouble(overlaps * step);

    for (auto n = 0; n < length; ++n)
        padded[n] = forward[n] * forward[n];

    auto columnSums = zeroesDouble(step);

    for (auto o = 0; o < overlaps; ++o)
        for (auto j = 0; j < step; ++j)
            columnSums[j] += padded[o * step + j];

    auto window = zeroesDouble(length);

    for (auto n = 0; n < length; ++n)
    {
        auto denominator = columnSums[n % step];
        window[n] = denominator == 0.0 ? 0.0 : forward[n] / denominator;
    }

    return window;
}

// irfft by the definition: the bins extended to the full Hermitian spectrum
// (X[N - k] = conj X[k], the imaginary parts of DC and Nyquist dropped as a
// real output requires), and x[n] = Re (1/N) sum_k X[k] e^{2 pi i k n / N}.
Vector<double> referenceIrfft(const Vector<std::complex<double>>& bins, int n)
{
    auto spectrum = Vector<std::complex<double>>();
    spectrum.resize(n);

    for (auto k = 0; k < n; ++k)
        spectrum[k] = 0.0;

    for (auto k = 0; k < bins.size() && k <= n / 2; ++k)
        spectrum[k] = bins[k];

    spectrum[0] = spectrum[0].real();

    if (n % 2 == 0)
        spectrum[n / 2] = spectrum[n / 2].real();

    for (auto k = 1; k < (n + 1) / 2; ++k)
        spectrum[n - k] = std::conj(spectrum[k]);

    auto samples = zeroesDouble(n);

    for (auto i = 0; i < n; ++i)
    {
        auto sum = std::complex<double> {};

        for (auto k = 0; k < n; ++k)
        {
            auto angle = 2.0 * std::numbers::pi * (double) ((long long) k * i % n) / n;
            sum += spectrum[k] * std::complex<double> {std::cos(angle), std::sin(angle)};
        }

        samples[i] = sum.real() / n;
    }

    return samples;
}

// Every frame windowed and overlap-added causally from sample 0, the whole
// sequence at once: output sample p is the sum of frame q's sample p - qH.
// Returns the first frames * step samples, interleaved by channel.
Vector<double> referenceInverseStft(const Vector<float>& spectrogram, int frames)
{
    auto window = referenceWindow(frameLength, frameStep);
    auto total = (frames - 1) * frameStep + frameLength;
    auto signal = zeroesDouble(total * channels);

    for (auto q = 0; q < frames; ++q)
        for (auto c = 0; c < channels; ++c)
        {
            auto bins = Vector<std::complex<double>>();

            for (auto k = 0; k < binCount; ++k)
            {
                auto at = (q * binCount + k) * 2 * channels + 2 * c;
                bins.push_back({spectrogram[at], spectrogram[at + 1]});
            }

            // keep_dc: the Nyquist bin is the zero the decoder never produced.
            bins.push_back({0.0, 0.0});

            auto frame = referenceIrfft(bins, fftLength);

            for (auto n = 0; n < frameLength; ++n)
                signal[(q * frameStep + n) * channels + c] += frame[n] * window[n];
        }

    signal.resize(frames * frameStep * channels);
    return signal;
}

// A spectrogram with the scale of a real one: bin magnitudes falling with
// frequency, DC imaginary parts nonzero (which the irfft must ignore).
Vector<float> spectrogramFor(int frames, unsigned seed)
{
    auto values = spreadValues(frames * binCount * 2 * channels, seed, 20.f);

    for (auto q = 0; q < frames; ++q)
        for (auto k = 0; k < binCount; ++k)
            for (auto j = 0; j < 2 * channels; ++j)
                values[(q * binCount + k) * 2 * channels + j] *= 1.f / (1.f + 0.05f * k);

    return values;
}

// Both kernels, one call: frames of new spectrogram in, frames * step samples
// out, the state carried from stateIn to stateOut.
struct IstftRun
{
    Vector<float> samples;
    Vector<float> state;
};

IstftRun runOnCpu(InverseStftFrames& transform,
                  OverlapAdd& overlap,
                  const Vector<float>& basis,
                  const Vector<float>& spectrogram,
                  const Vector<float>& state,
                  int frames)
{
    auto run = IstftRun {sized(frames * frameStep * channels), sized(state.size())};
    auto frameBuffer = sized(frames * channels * frameLength);

    transform.setShape(binCount, channels, frameLength);
    transform.rowCount = (unsigned) (frames * channels);
    overlap.setShape(frames, channels, frameLength, frameStep);

    auto transformExecutor = eacp::GPU::CpuCompute::Executor {transform};
    auto transformBindings = eacp::GPU::CpuCompute::Bindings {};
    check(transformBindings.set(transform.input, spanOf(spectrogram)));
    check(transformBindings.set(transform.basis, spanOf(basis)));
    check(transformBindings.set(transform.frames, spanOf(frameBuffer)));

    auto grid = transform.gridFor(frames);
    check(transformExecutor.dispatch(transformBindings, grid.width, grid.height));

    auto overlapExecutor = eacp::GPU::CpuCompute::Executor {overlap};
    auto overlapBindings = eacp::GPU::CpuCompute::Bindings {};
    auto constFrames = std::span<const float> {frameBuffer.data(), (std::size_t) frameBuffer.size()};
    check(overlapBindings.set(overlap.frames, constFrames));
    check(overlapBindings.set(overlap.stateIn, spanOf(state)));
    check(overlapBindings.set(overlap.output, spanOf(run.samples)));
    check(overlapBindings.set(overlap.stateOut, spanOf(run.state)));

    auto overlapGrid = overlap.grid();
    check(overlapExecutor.dispatch(overlapBindings, overlapGrid.width, overlapGrid.height));
    return run;
}

IstftRun runOnGpu(InverseStftFrames& transform,
                  OverlapAdd& overlap,
                  const eacp::GPU::Buffer& basisBuffer,
                  const Vector<float>& spectrogram,
                  const Vector<float>& state,
                  int frames,
                  double* milliseconds = nullptr)
{
    auto& device = eacp::GPU::Device::shared();
    auto input = storageOf(spectrogram);
    auto frameBuffer = outputFor(frames * channels * frameLength);
    auto stateIn = storageOf(state);
    auto stateOut = outputFor(state.size());
    auto samples = outputFor(frames * frameStep * channels);

    transform.setShape(binCount, channels, frameLength);
    transform.input = input;
    transform.basis = basisBuffer;
    transform.frames = frameBuffer;

    overlap.setShape(frames, channels, frameLength, frameStep);
    overlap.frames = frameBuffer;
    overlap.stateIn = stateIn;
    overlap.output = samples;
    overlap.stateOut = stateOut;

    transform.prepare();
    overlap.prepare();
    check(transform.isValid() && overlap.isValid(), "gpu: the pipelines built");

    auto commands = device.makeCommandBuffer();

    {
        auto pass = commands.beginCompute("istft");
        transform.dispatch(pass, frames);
        overlap.dispatch(pass);
    }

    commands.commit();

    if (milliseconds != nullptr)
        for (const auto& pass: commands.timings().passes)
            *milliseconds = pass.milliseconds;

    return {readBack(samples, frames * frameStep * channels), readBack(stateOut, state.size())};
}

// Float32 sums of 960 products each, against double: the output's scale is
// set by bins of up to 20, so an absolute tolerance of a few 1e-5 on samples
// of order one is a float32 rounding, not a semantic difference.
constexpr auto istftTolerance = 2e-5;
} // namespace

// The window and the basis as built, against the references above.
auto tIstftWindow = test("EDSL/Codec/InverseStft/window") = []
{
    auto window = inverseStftWindow(frameLength, frameStep);
    auto expected = referenceWindow(frameLength, frameStep);
    check(allClose(window, expected, 1e-7, "window"));

    // An odd step that does not divide the frame, where the padding to a whole
    // number of overlaps matters.
    check(allClose(inverseStftWindow(10, 3), referenceWindow(10, 3), 1e-7, "odd window"));
};

// Several calls of a few frames each, the state ping-ponged between them, the
// samples concatenated: equal to the whole sequence through the
// double-precision definition.
auto tIstftStreaming = test("EDSL/Codec/InverseStft/matchesDefinition") = []
{
    constexpr auto calls = 3;
    constexpr auto framesPerCall = 4;
    constexpr auto totalFrames = calls * framesPerCall;

    auto spectrogram = spectrogramFor(totalFrames, 2026u);
    auto expected = referenceInverseStft(spectrogram, totalFrames);

    auto window = inverseStftWindow(frameLength, frameStep);
    auto basis = inverseStftBasis(fftLength, frameLength, binCount, 0, window);
    auto transform = InverseStftFrames {};
    auto overlap = OverlapAdd {};

    auto slice = [&](int call)
    {
        auto part = sized(framesPerCall * binCount * 2 * channels);

        for (auto i = 0; i < part.size(); ++i)
            part[i] = spectrogram[call * part.size() + i];

        return part;
    };

    auto runAll = [&](bool onGpu)
    {
        auto state = filledWith((frameLength - frameStep) * channels, 0.f);
        auto samples = Vector<float>();
        auto basisBuffer = onGpu ? std::optional {storageOf(basis)} : std::nullopt;

        for (auto call = 0; call < calls; ++call)
        {
            auto run = onGpu ? runOnGpu(transform, overlap, *basisBuffer, slice(call), state, framesPerCall)
                             : runOnCpu(transform, overlap, basis, slice(call), state, framesPerCall);

            for (auto i = 0; i < run.samples.size(); ++i)
                samples.push_back(run.samples[i]);

            state = run.state;
        }

        return samples;
    };

    check(allClose(runAll(false), expected, istftTolerance, "cpu"));

    if (hasDevice())
        check(allClose(runAll(true), expected, istftTolerance, "gpu"));
};

// One frame a call (the smallest step), and an odd channel count with a row
// block left ragged: three channels, five frames, so 15 rows over blocks of 8.
auto tIstftOneFrameCalls = test("EDSL/Codec/InverseStft/oneFrameCalls") = []
{
    constexpr auto totalFrames = 5;

    auto spectrogram = spectrogramFor(totalFrames, 7u);
    auto expected = referenceInverseStft(spectrogram, totalFrames);

    auto window = inverseStftWindow(frameLength, frameStep);
    auto basis = inverseStftBasis(fftLength, frameLength, binCount, 0, window);
    auto transform = InverseStftFrames {};
    auto overlap = OverlapAdd {};

    auto state = filledWith((frameLength - frameStep) * channels, 0.f);
    auto samples = Vector<float>();

    for (auto call = 0; call < totalFrames; ++call)
    {
        auto part = sized(binCount * 2 * channels);

        for (auto i = 0; i < part.size(); ++i)
            part[i] = spectrogram[call * part.size() + i];

        auto run = runOnCpu(transform, overlap, basis, part, state, 1);

        for (auto i = 0; i < run.samples.size(); ++i)
            samples.push_back(run.samples[i]);

        state = run.state;
    }

    check(allClose(samples, expected, istftTolerance, "cpu one frame a call"));

    // Ragged row blocks: the transform alone over 3 channels x 5 frames.
    constexpr auto oddChannels = 3;
    auto input = spreadValues(totalFrames * binCount * 2 * oddChannels, 9u, 4.f);
    auto frames = sized(totalFrames * oddChannels * frameLength);

    transform.setShape(binCount, oddChannels, frameLength);
    transform.rowCount = (unsigned) (totalFrames * oddChannels);

    auto executor = eacp::GPU::CpuCompute::Executor {transform};
    auto bindings = eacp::GPU::CpuCompute::Bindings {};
    check(bindings.set(transform.input, spanOf(input)));
    check(bindings.set(transform.basis, spanOf(basis)));
    check(bindings.set(transform.frames, spanOf(frames)));
    auto grid = transform.gridFor(totalFrames);
    check(executor.dispatch(bindings, grid.width, grid.height));

    auto expectedFrames = zeroesDouble(frames.size());
    auto referenceWin = referenceWindow(frameLength, frameStep);

    for (auto q = 0; q < totalFrames; ++q)
        for (auto c = 0; c < oddChannels; ++c)
        {
            auto bins = Vector<std::complex<double>>();

            for (auto k = 0; k < binCount; ++k)
            {
                auto at = (q * binCount + k) * 2 * oddChannels + 2 * c;
                bins.push_back({input[at], input[at + 1]});
            }

            auto frame = referenceIrfft(bins, fftLength);

            for (auto n = 0; n < frameLength; ++n)
                expectedFrames[(q * oddChannels + c) * frameLength + n] =
                    frame[n] * referenceWin[n];
        }

    check(allClose(frames, expectedFrames, istftTolerance, "cpu ragged rows"));
};

// One token's worth (four decoder frames, stereo) on the GPU, timed.
auto tIstftTiming = test("EDSL/Codec/InverseStft/gpuTiming") = []
{
    if (!hasDevice())
        return;

    auto window = inverseStftWindow(frameLength, frameStep);
    auto basis = inverseStftBasis(fftLength, frameLength, binCount, 0, window);
    auto basisBuffer = storageOf(basis);
    auto transform = InverseStftFrames {};
    auto overlap = OverlapAdd {};
    auto spectrogram = spectrogramFor(4, 3u);
    auto state = filledWith((frameLength - frameStep) * channels, 0.f);

    auto best = 1e9;

    for (auto i = 0; i < 10; ++i)
    {
        auto ms = 0.0;
        runOnGpu(transform, overlap, basisBuffer, spectrogram, state, 4, &ms);
        best = std::min(best, ms);
    }

    std::printf("    inverse STFT + overlap-add, 4 frames x 2 channels: %.4f ms\n", best);
};
