#include "Harness.h"

#include <algorithm>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using Mode = Sampler::Mode;

// depthformer.py's sampling, in scalar C++: the topK-th largest by sorting,
// mask below it, add temperature * noise, first index of the maximum.
std::uint32_t sampleReference(const float* logits,
                              const float* noise,
                              int count,
                              int topK,
                              float temperature,
                              Mode mode)
{
    auto kth = -std::numeric_limits<float>::infinity();

    if (mode == Mode::Gumbel && topK > 0 && topK < count)
    {
        auto sorted = std::vector<float>(logits, logits + count);
        std::sort(sorted.begin(), sorted.end());
        kth = sorted[(std::size_t) (count - topK)];
    }

    auto best = -std::numeric_limits<float>::infinity();
    auto bestIndex = 0u;

    for (auto i = 0; i < count; ++i)
    {
        auto value = logits[i];

        if (mode == Mode::Gumbel)
        {
            auto kept = value >= kth ? value : Sampler::maskedLogit;
            value = kept + temperature * noise[i];
        }

        if (value > best)
        {
            best = value;
            bestIndex = (std::uint32_t) i;
        }
    }

    return bestIndex;
}

// Gumbel noise, -log(-log(u)), from the standard's generator.
Vector<float> gumbelNoise(int count, unsigned seed)
{
    auto engine = std::mt19937 {seed};
    auto noise = sized(count);

    for (auto i = 0; i < count; ++i)
    {
        auto u = ((double) (engine() % 1000000u) + 0.5) / 1000000.0;
        noise[i] = (float) -std::log(-std::log(u));
    }

    return noise;
}

struct Case
{
    Mode mode = Mode::Gumbel;
    int rows = 1;
    int count = 1024;
    int topK = 40;
    float temperature = 1.f;
    int idOffset = 0;
    int lanes = 32;
    int maxLogits = 1024;
    // Per row: Sampler::noForcedToken or the id to store instead (empty: no
    // forcing); rows land at tokens[tokenIndex + row].
    Vector<std::uint32_t> forced;
    int tokenIndex = 0;
};

void checkSampler(const Case& c, const Vector<float>& logits, const Vector<float>& noise)
{
    auto expected = Vector<double>();

    for (auto row = 0; row < c.rows; ++row)
        expected.push_back(sampleReference(logits.data() + row * c.count,
                                           noise.data() + row * c.count,
                                           c.count,
                                           c.topK,
                                           c.temperature,
                                           c.mode)
                           + c.idOffset);

    auto forcing = !c.forced.empty();

    for (auto row = 0; row < c.rows && forcing; ++row)
        if (c.forced[c.tokenIndex + row] != Sampler::noForcedToken)
            expected[row] = c.forced[c.tokenIndex + row];

    auto options = Sampler::Options {};
    options.mode = c.mode;
    options.lanes = c.lanes;
    options.maxLogits = c.maxLogits;
    auto kernel = Sampler {options};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.logits, logits);

            if (c.mode == Mode::Gumbel)
                run.in(kernel.noise, noise);

            auto slots = c.tokenIndex + c.rows;
            auto tokens = run.out(kernel.tokens, uintsFilledWith(slots, 0xdeadbeefu));
            run.in(kernel.forced, forcing ? c.forced : uintsFilledWith(slots, Sampler::noForcedToken));

            kernel.logitCount = (unsigned) c.count;
            kernel.topK = (unsigned) c.topK;
            kernel.idOffset = (unsigned) c.idOffset;
            kernel.temperature = c.temperature;
            kernel.tokenIndex = (unsigned) c.tokenIndex;
            kernel.forcing = forcing ? 1u : 0u;

            run.dispatch(kernel, c.rows * (int) kernel.lanes);

            const auto& result = run.uintsOf(tokens);

            for (auto i = 0; i < c.tokenIndex; ++i)
                check(result[i] == 0xdeadbeefu, std::string(run.name()) + ": slot before tokenIndex untouched");

            for (auto row = 0; row < c.rows; ++row)
                check((double) result[c.tokenIndex + row] == expected[row],
                      std::string(run.name()) + ": row " + std::to_string(row) + " picked "
                          + std::to_string(result[row]) + ", expected "
                          + std::to_string((std::uint32_t) expected[row]));
        });
}

// Logits on a grid coarse enough that many repeat, so ties at the k-th value
// and at the maximum both occur.
Vector<float> coarseLogits(int count, unsigned seed)
{
    auto values = spreadValues(count, seed, 8.f);

    for (auto i = 0; i < count; ++i)
        values[i] = std::round(values[i] * 4.f) / 4.f;

    return values;
}
} // namespace

// The depth transformer's case: one level's 1024-logit window, top-40, with
// noise, picked ids offset into the full vocabulary.
auto tSamplerTopK = test("EDSL/LM/Sampler/topKGumbel") = []
{
    auto c = Case {};
    c.rows = 6;
    c.idOffset = 2048;

    for (const auto topK: {1, 2, 40, 1023, 1024, 0})
    {
        c.topK = topK;
        checkSampler(c,
                     spreadValues(c.rows * c.count, 151u + (unsigned) topK, 10.f),
                     gumbelNoise(c.rows * c.count, 152u + (unsigned) topK));
    }
};

// Many equal logits: the k-th largest counts duplicates (logit >= kth keeps
// every tie), and argmax keeps the lowest index.
auto tSamplerTies = test("EDSL/LM/Sampler/ties") = []
{
    auto c = Case {};
    c.rows = 4;
    c.count = 333;
    c.topK = 7;

    // Temperature zero: argmax of the masked logits alone, where ties at the
    // maximum decide.
    c.temperature = 0.f;
    checkSampler(c, coarseLogits(c.rows * c.count, 161u), gumbelNoise(c.rows * c.count, 162u));

    // A small temperature: the noise breaks some ties but the cut decides
    // which tokens are reachable at all.
    c.temperature = 0.3f;
    checkSampler(c, coarseLogits(c.rows * c.count, 163u), gumbelNoise(c.rows * c.count, 164u));
};

auto tSamplerGreedy = test("EDSL/LM/Sampler/greedy") = []
{
    auto c = Case {};
    c.mode = Mode::Greedy;
    c.rows = 3;
    c.count = 1001;
    c.idOffset = 5;

    for (const auto lanes: {32, 256, 1024})
    {
        c.lanes = lanes;
        checkSampler(c,
                     coarseLogits(c.rows * c.count, 171u),
                     filledWith(c.rows * c.count, 0.f));
    }
};

// Wider groups (threadgroup folds rather than SIMD ones) and a larger
// register budget, on a ragged count.
auto tSamplerGroupWidths = test("EDSL/LM/Sampler/groupWidths") = []
{
    auto c = Case {};
    c.rows = 2;
    c.count = 1500;
    c.maxLogits = 2048;
    c.topK = 40;
    c.idOffset = 6;

    for (const auto lanes: {32, 64, 256})
    {
        c.lanes = lanes;
        checkSampler(c,
                     coarseLogits(c.rows * c.count, 175u + (unsigned) lanes),
                     gumbelNoise(c.rows * c.count, 176u + (unsigned) lanes));
    }
};

// The depthformer's use: level L's token at tokens[L], a forced id replacing
// the sample where one is given and the sample kept where not.
auto tSamplerForced = test("EDSL/LM/Sampler/forcedAndTokenIndex") = []
{
    for (const auto mode: {Mode::Gumbel, Mode::Greedy})
    {
        auto c = Case {};
        c.mode = mode;
        c.rows = 3;
        c.tokenIndex = 5;
        c.idOffset = 6 + 5 * 1024;
        c.forced = uintsFilledWith(c.tokenIndex + c.rows, Sampler::noForcedToken);
        c.forced[c.tokenIndex + 1] = 6 + 5 * 1024 + 77;
        checkSampler(c,
                     spreadValues(c.rows * c.count, 191u, 10.f),
                     gumbelNoise(c.rows * c.count, 192u));
    }
};

// Negative logits throughout (the order-preserving key's other half).
auto tSamplerNegative = test("EDSL/LM/Sampler/negativeLogits") = []
{
    auto c = Case {};
    c.count = 517;
    c.topK = 13;

    auto logits = spreadValues(c.count, 181u, 5.f);

    for (auto i = 0; i < c.count; ++i)
        logits[i] = logits[i] - 20.f;

    checkSampler(c, logits, gumbelNoise(c.count, 182u));
};
