#include "Harness.h"

#include <limits>

using namespace nano;
using namespace MRT;
using namespace MRT::EDSL;

namespace
{
using QueryScale = SingleQueryAttention::QueryScale;

struct Case
{
    int heads = 1;
    int headDim = 128;
    int keyCount = 1;
    int queryOffset = 0;
    int keyOffset = 0;
    int keyStride = 0; // 0: heads * headDim
    int valueOffset = 0;
    int valueStride = 0; // 0: heads * headDim
    float scale = 1.f;
    float logitCap = 0.f;
    bool sink = false;
    QueryScale queryScale = QueryScale::None;
    int simdGroups = 16;
    int keysPerStep = 1;
    int maxKeys = 64;
    int maxHeadDim = 128;
};

struct Data
{
    Vector<float> query;
    Vector<float> keys;
    Vector<float> values;
    Vector<float> valid;
    Vector<float> sinkKeys;
    Vector<float> sinkValues;
    Vector<float> queryScale;
};

int widthOf(const Case& c)
{
    return c.heads * c.headDim;
}

int keyStrideOf(const Case& c)
{
    return c.keyStride == 0 ? widthOf(c) : c.keyStride;
}

int valueStrideOf(const Case& c)
{
    return c.valueStride == 0 ? widthOf(c) : c.valueStride;
}

Vector<double> reference(const Case& c, const Data& data)
{
    auto expected = Vector<double>();
    expected.resize(widthOf(c));

    for (auto h = 0; h < c.heads; ++h)
    {
        auto scores = Vector<double>();
        auto rows = Vector<int>(); // key index, -1 for the sink

        auto scoreOf = [&](auto&& keyAt)
        {
            auto total = 0.0;

            for (auto d = 0; d < c.headDim; ++d)
            {
                auto q = (double) data.query[c.queryOffset + h * c.headDim + d];

                if (c.queryScale == QueryScale::PerDim)
                    q *= data.queryScale[d];

                total += q * keyAt(d);
            }

            total *= c.scale;
            return c.logitCap > 0.f ? softcapReference(total, c.logitCap) : total;
        };

        for (auto j = 0; j < c.keyCount; ++j)
        {
            if (data.valid[j] == 0.f)
                continue;

            auto base = c.keyOffset + j * keyStrideOf(c) + h * c.headDim;
            scores.push_back(scoreOf([&](int d) { return (double) data.keys[base + d]; }));
            rows.push_back(j);
        }

        if (c.sink)
        {
            scores.push_back(scoreOf([&](int d)
                                     { return (double) data.sinkKeys[h * c.headDim + d]; }));
            rows.push_back(-1);
        }

        auto peak = -std::numeric_limits<double>::infinity();

        for (auto i = 0; i < scores.size(); ++i)
            peak = std::max(peak, scores[i]);

        auto total = 0.0;

        for (auto i = 0; i < scores.size(); ++i)
        {
            scores[i] = std::exp(scores[i] - peak);
            total += scores[i];
        }

        for (auto d = 0; d < c.headDim; ++d)
        {
            auto sum = 0.0;

            for (auto i = 0; i < scores.size(); ++i)
            {
                auto value =
                    rows[i] < 0 ? (double) data.sinkValues[h * c.headDim + d]
                                : (double) data.values[c.valueOffset + rows[i] * valueStrideOf(c)
                                                       + h * c.headDim + d];
                sum += scores[i] * value;
            }

            expected[h * c.headDim + d] = total > 0.0 ? sum / total : 0.0;
        }
    }

    return expected;
}

// The cache's slots hold NaN wherever they are not valid: a kernel that
// weighted an empty slot by zero rather than skipping it fails.
Data makeData(const Case& c, const Vector<float>& valid, unsigned seed)
{
    auto data = Data {};
    auto keySpan = c.keyOffset + c.keyCount * keyStrideOf(c);
    auto valueSpan = c.valueOffset + c.keyCount * valueStrideOf(c);

    data.query = spreadValues(c.queryOffset + widthOf(c), seed, 1.f);
    data.keys = spreadValues(keySpan, seed + 1u, 1.f);
    data.values = spreadValues(valueSpan, seed + 2u, 2.f);
    data.valid = valid;
    data.sinkValues = spreadValues(widthOf(c), seed + 4u, 2.f);
    data.queryScale = perDimScaleFactors(spreadValues(c.headDim, seed + 5u, 1.5f));

    // Magenta RT's sink key is stored for the scaled query: sink_key /
    // q_scale_vec. The kernel scores it against q' like any key, which is
    // what the reference below does with the same buffer.
    auto sinkKey = spreadValues(widthOf(c), seed + 3u, 1.f);
    data.sinkKeys = c.queryScale == QueryScale::PerDim
                        ? sinkKeysForScaledQuery(sinkKey, data.queryScale)
                        : sinkKey;

    const auto nan = std::numeric_limits<float>::quiet_NaN();

    for (auto j = 0; j < c.keyCount; ++j)
    {
        if (valid[j] != 0.f)
            continue;

        for (auto i = 0; i < widthOf(c); ++i)
        {
            data.keys[c.keyOffset + j * keyStrideOf(c) + i] = nan;
            data.values[c.valueOffset + j * valueStrideOf(c) + i] = nan;
        }
    }

    return data;
}

Vector<float> validity(int count, int validCount, int stride = 1)
{
    // validCount slots marked valid, spread every `stride` slots and wrapping:
    // a ring that has filled out of order.
    auto valid = filledWith(count, 0.f);

    for (auto i = 0; i < validCount; ++i)
        valid[(i * stride) % count] = 1.f;

    return valid;
}

void checkAttention(const Case& c, const Vector<float>& valid, unsigned seed)
{
    const auto data = makeData(c, valid, seed);
    const auto expected = reference(c, data);

    auto options = SingleQueryAttention::Options {};
    options.sink = c.sink;
    options.queryScale = c.queryScale;
    options.simdGroups = c.simdGroups;
    options.keysPerStep = c.keysPerStep;
    options.maxKeys = c.maxKeys;
    options.maxHeadDim = c.maxHeadDim;

    auto kernel = SingleQueryAttention {options};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.query, data.query);
            run.in(kernel.keys, data.keys);
            run.in(kernel.values, data.values);
            run.in(kernel.keyValid, data.valid);

            if (c.sink)
            {
                run.in(kernel.sinkKeys, data.sinkKeys);
                run.in(kernel.sinkValues, data.sinkValues);
            }

            if (c.queryScale == QueryScale::PerDim)
                run.in(kernel.queryScale, data.queryScale);

            auto output = run.out(kernel.output, filledWith(widthOf(c), -777.f));

            kernel.headDim = (unsigned) c.headDim;
            kernel.keyCount = (unsigned) c.keyCount;
            kernel.queryOffset = (unsigned) c.queryOffset;
            kernel.keyOffset = (unsigned) c.keyOffset;
            kernel.keyStride = (unsigned) keyStrideOf(c);
            kernel.valueOffset = (unsigned) c.valueOffset;
            kernel.valueStride = (unsigned) valueStrideOf(c);
            kernel.scale = c.scale;
            kernel.logitCap = c.logitCap;

            run.dispatch(kernel, c.heads * (int) kernel.lanes);

            allClose(run.floatsOf(output), expected, 1e-4, run.name());
        });
}
} // namespace

// The temporal transformer's self-attention: 8 heads of 128, a window of 41
// past steps plus the current one, one sink, the per-dim query scale and an
// SDPA scale of 1; the ring only partly filled, out of order.
auto tAttentionTemporal = test("EDSL/LM/Attention/temporalWindowWithSink") = []
{
    auto c = Case {};
    c.heads = 8;
    c.keyCount = 42;
    c.sink = true;
    c.queryScale = QueryScale::PerDim;

    checkAttention(c, validity(42, 42), 11u);
    checkAttention(c, validity(42, 17, 5), 12u);
    checkAttention(c, validity(42, 1), 13u);
};

// The depth transformer's: 6 heads, a causal prefix of a 12-slot cache, no
// sink, 1/sqrt(d) scaling.
auto tAttentionDepth = test("EDSL/LM/Attention/depthCausal") = []
{
    auto c = Case {};
    c.heads = 6;
    c.keyCount = 12;
    c.scale = 1.f / std::sqrt(128.f);

    for (const auto filled: {1, 5, 12})
        checkAttention(c, validity(12, filled), 20u + (unsigned) filled);
};

// Odd shapes, a combined [L, 2, heads, headDim] K/V layout (cross-attention
// from one projection), a query at an offset, and a logit cap.
auto tAttentionStridedLayouts = test("EDSL/LM/Attention/stridedLayoutsAndCap") = []
{
    auto c = Case {};
    c.heads = 3;
    c.headDim = 36;
    c.keyCount = 7;
    c.queryOffset = 8;
    c.keyOffset = 4;
    c.keyStride = 2 * 3 * 36;
    c.valueOffset = 4 + 3 * 36;
    c.valueStride = 2 * 3 * 36;
    c.scale = 0.7f;
    c.logitCap = 2.5f;

    checkAttention(c, validity(7, 6, 3), 31u);

    c.sink = true;
    c.queryScale = QueryScale::PerDim;
    checkAttention(c, validity(7, 4), 32u);
};

// The group width is a knob: one SIMD group, two, four.
auto tAttentionLaneCounts = test("EDSL/LM/Attention/laneCounts") = []
{
    auto c = Case {};
    c.heads = 5;
    c.keyCount = 43;
    c.sink = true;

    for (const auto simdGroups: {1, 2, 4, 16})
        for (const auto keysPerStep: {1, 3, 4})
        {
            c.simdGroups = simdGroups;
            c.keysPerStep = keysPerStep;
            checkAttention(c, validity(43, 30, 7), 40u + (unsigned) (simdGroups * keysPerStep));
        }
};

// Heads wider than 128: two quads per lane.
auto tAttentionWideHeads = test("EDSL/LM/Attention/wideHeads") = []
{
    auto c = Case {};
    c.heads = 2;
    c.headDim = 200;
    c.maxHeadDim = 256;
    c.keyCount = 11;
    c.sink = true;
    c.queryScale = QueryScale::PerDim;

    checkAttention(c, validity(11, 9, 2), 45u);
};

// More keys than a group has lanes, with a larger score buffer.
auto tAttentionManyKeys = test("EDSL/LM/Attention/manyKeys") = []
{
    auto c = Case {};
    c.heads = 2;
    c.headDim = 64;
    c.keyCount = 201;
    c.maxKeys = 256;
    c.scale = 0.125f;

    checkAttention(c, validity(201, 150, 3), 51u);
};

// Nothing to attend to: zeros without a sink (zero_fully_masked), the sink's
// value with one.
auto tAttentionFullyMasked = test("EDSL/LM/Attention/fullyMasked") = []
{
    auto c = Case {};
    c.heads = 2;
    c.keyCount = 9;

    checkAttention(c, validity(9, 0), 61u);

    c.sink = true;
    checkAttention(c, validity(9, 0), 62u);
};

// One step into a ring slot, from a fused QKV buffer at its K and V offsets.
auto tKVCacheAppend = test("EDSL/LM/Attention/kvCacheAppend") = []
{
    constexpr auto width = 3 * 36;
    constexpr auto capacity = 5;
    constexpr auto slot = 3;

    const auto qkv = spreadValues(3 * width, 71u, 1.f);
    const auto keyCache = spreadValues(capacity * width, 72u, 1.f);
    const auto valueCache = spreadValues(capacity * width, 73u, 1.f);
    const auto valid = validity(capacity, 2);

    auto expectedKeys = Vector<double>();
    auto expectedValues = Vector<double>();
    auto expectedValid = Vector<double>();

    for (auto i = 0; i < capacity * width; ++i)
    {
        auto inSlot = i / width == slot;
        expectedKeys.push_back(inSlot ? qkv[width + i % width] : keyCache[i]);
        expectedValues.push_back(inSlot ? qkv[2 * width + i % width] : valueCache[i]);
    }

    for (auto i = 0; i < capacity; ++i)
        expectedValid.push_back(i == slot ? 1.0 : valid[i]);

    auto kernel = KVCacheAppend {};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.keys, qkv);
            run.in(kernel.values, qkv);
            auto keys = run.out(kernel.keyCache, keyCache);
            auto values = run.out(kernel.valueCache, valueCache);
            auto flags = run.out(kernel.keyValid, valid);

            kernel.width = (unsigned) width;
            kernel.keyOffset = (unsigned) width;
            kernel.valueOffset = (unsigned) (2 * width);
            kernel.slot = (unsigned) slot;

            run.dispatch(kernel, width);

            allClose(run.floatsOf(keys), expectedKeys, 0.0, run.name());
            allClose(run.floatsOf(values), expectedValues, 0.0, run.name());
            allClose(run.floatsOf(flags), expectedValid, 0.0, run.name());
        });
};

// The host side of the confirmed semantics: q_scale_vec in bf16, and a sink
// key that scored against q' gives what the raw sink key gives against q (to
// bf16's precision, since sink_key / q_scale_vec is stored rounded).
auto tAttentionScaleHelpers = test("EDSL/LM/Attention/perDimScaleAndSinkHelpers") = []
{
    constexpr auto headDim = 128;

    // A zero parameter is plain 1/sqrt(d), in bf16: bf16(1.442695041/sqrt(128))
    // * bf16(log(2)) rounded.
    auto zeros = perDimScaleFactors(filledWith(headDim, 0.f));
    auto expectedZero = fromBFloat16(toBFloat16(
        fromBFloat16(toBFloat16(1.442695041f / std::sqrt(128.f)))
        * fromBFloat16(toBFloat16(std::log(2.f)))));

    for (auto d = 0; d < headDim; ++d)
        check(zeros[d] == expectedZero);

    check(std::abs(zeros[0] - 1.f / std::sqrt(128.f)) < 2e-3f);

    // Every factor is a bf16 value.
    auto factors = perDimScaleFactors(spreadValues(headDim, 191u, 2.f));

    for (auto d = 0; d < headDim; ++d)
        check(fromBFloat16(toBFloat16(factors[d])) == factors[d]);

    auto heads = 3;
    auto query = spreadValues(heads * headDim, 192u, 1.f);
    auto sinkKey = spreadValues(heads * headDim, 193u, 1.f);
    auto sinkKeys = sinkKeysForScaledQuery(sinkKey, factors);

    for (auto h = 0; h < heads; ++h)
    {
        auto raw = 0.0;
        auto scaled = 0.0;
        auto magnitude = 0.0;

        for (auto d = 0; d < headDim; ++d)
        {
            auto i = h * headDim + d;
            raw += (double) query[i] * sinkKey[i];
            scaled += (double) query[i] * factors[d] * sinkKeys[i];
            magnitude += std::abs((double) query[i] * sinkKey[i]);
        }

        check(std::abs(raw - scaled) <= magnitude / 256.0);
    }
};

namespace
{
struct WindowCase
{
    bool sink = false;
    int heads = 2;
    int window = 13;
    int ringSize = 12;
    int newestSlot = 0;
    int available = 1;
};

// WindowAttention against a double reference of the same positions: the
// query scaled and rounded to bf16 on the host, the ring slots of frames that
// are not in the window filled with NaN (so a read of one shows), and one
// bf16 ulp (plus a little) allowed for the rounded output.
void checkWindowAttention(const WindowCase& c, unsigned seed)
{
    constexpr auto headDim = 128;
    const auto width = c.heads * headDim;
    const auto bf16 = [](double v) { return (double) fromBFloat16(toBFloat16((float) v)); };

    auto query = spreadValues(width, seed, 1.f);
    auto scale = spreadValues(headDim, seed + 1u, 0.2f);
    auto keys = spreadValues(c.ringSize * width, seed + 2u, 1.f);
    auto values = spreadValues(c.ringSize * width, seed + 3u, 1.f);
    auto sinkKeys = spreadValues(width, seed + 4u, 1.f);
    auto sinkValues = spreadValues(width, seed + 5u, 1.f);

    for (auto d = 0; d < headDim; ++d)
        scale[d] = (float) bf16(1.0 + scale[d]);

    // Which slots hold a frame of the window.
    auto used = std::vector<bool>((std::size_t) c.ringSize, false);

    for (auto age = 0; age < c.available; ++age)
        used[(c.newestSlot + c.ringSize - age % c.ringSize) % c.ringSize] = true;

    for (auto s = 0; s < c.ringSize; ++s)
        if (!used[s])
            for (auto i = 0; i < width; ++i)
                keys[s * width + i] = values[s * width + i] = std::numeric_limits<float>::quiet_NaN();

    auto expected = Vector<double>();
    expected.resize(width, 0.0);

    for (auto h = 0; h < c.heads; ++h)
    {
        auto q = Vector<double>();

        for (auto d = 0; d < headDim; ++d)
            q.push_back(bf16((double) query[h * headDim + d] * scale[d]));

        auto scores = Vector<double>();
        auto rows = Vector<const float*>();
        auto addRow = [&](const float* k, const float* v)
        {
            auto s = 0.0;

            for (auto d = 0; d < headDim; ++d)
                s += q[d] * k[d];

            scores.push_back(s);
            rows.push_back(v);
        };

        if (c.sink)
            addRow(sinkKeys.data() + h * headDim, sinkValues.data() + h * headDim);

        for (auto age = 0; age < c.available; ++age)
        {
            auto slot = (c.newestSlot + c.ringSize - age % c.ringSize) % c.ringSize;
            addRow(keys.data() + slot * width + h * headDim, values.data() + slot * width + h * headDim);
        }

        auto peak = *std::max_element(scores.begin(), scores.end());
        auto total = 0.0;

        for (auto& s: scores)
            total += (s = std::exp(s - peak));

        for (auto d = 0; d < headDim; ++d)
        {
            auto o = 0.0;

            for (auto j = 0; j < scores.size(); ++j)
                o += scores[j] * rows[j][d];

            expected[h * headDim + d] = o / total;
        }
    }

    auto kernel = WindowAttention {{.sink = c.sink, .maxPositions = c.window + (c.sink ? 1 : 0)}};

    forEachBackend(
        [&](bool onDevice)
        {
            auto run = KernelRun {onDevice};
            run.in(kernel.query, query);
            run.in(kernel.keys, keys);
            run.in(kernel.values, values);
            run.in(kernel.sinkKeys, sinkKeys);
            run.in(kernel.sinkValues, sinkValues);
            run.in(kernel.queryScale, scale);
            auto output = run.out(kernel.output, filledWith(width, -777.f));

            kernel.width = (unsigned) width;
            kernel.window = (unsigned) c.window;
            kernel.ringSize = (unsigned) c.ringSize;
            kernel.newestSlot = (unsigned) c.newestSlot;
            kernel.available = (unsigned) c.available;

            run.dispatch(kernel, c.heads * (int) kernel.lanes);

            allClose(run.floatsOf(output), expected, 1.0 / 128.0, run.name());
        });
}
} // namespace

// The temporal stack's windows (42 frames + sink, a ring of 42) as the ring
// fills and after it has wrapped, and the depth stack's (13 positions, a ring
// of 12, level L sees L + 1).
auto tWindowAttention = test("EDSL/LM/Attention/windowAttentionMlxOrder") = []
{
    for (const auto step: {0, 1, 4, 41, 42, 50, 97})
        checkWindowAttention({.sink = true,
                              .heads = 3,
                              .window = 42,
                              .ringSize = 42,
                              .newestSlot = step % 42,
                              .available = std::min(step + 1, 42)},
                             900u + (unsigned) step);

    for (const auto level: {0, 1, 5, 11})
        checkWindowAttention({.sink = false,
                              .heads = 2,
                              .window = 13,
                              .ringSize = 12,
                              .newestSlot = level,
                              .available = level + 1},
                             950u + (unsigned) level);
};
