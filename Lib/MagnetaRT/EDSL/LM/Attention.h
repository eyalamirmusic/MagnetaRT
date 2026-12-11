#pragma once

#include "../Reduce.h"

namespace MRT::EDSL
{
// Multi-head attention for the one query a decode step has, over a short set
// of keys: the temporal transformer's local window (max_past_horizon 41, plus
// the current step, plus one attention sink) for self- and cross-attention,
// and the depth transformer's causal run over at most 12 levels. NoPE: no
// positional encoding touches q or k.
//
// One group of simdGroups SIMD groups per head (dispatchHeads(pass, heads)).
// Lane l of every SIMD group owns head dims [4l, 4l + 4) (and +128, +256 ...
// when maxHeadDim is wider), so one key row is one coalesced 16-byte read per
// lane and a score is one simdSum. The group
//   1. loads its query quad into registers, scaled per dimension when
//      QueryScale::PerDim is on (q[d] * queryScale[d]);
//   2. scores the keys keysPerStep at a time per SIMD group — the loads of
//      all of them issued before any is folded, which is what keeps a short
//      cache from being a chain of dependent memory latencies: scale *
//      dot(q, k_j), the optional logit soft cap, then the validity mask
//      (keyValid[j] == 0 drops the key: an empty cache slot, or a position
//      past the causal edge); plus the sink key, when Sink is on, always
//      valid; the scores go to threadgroup memory;
//   3. has every thread take the maximum and the exponentials' sum over
//      those few scores itself (an ordinary f32 softmax, no fold needed);
//   4. accumulates the probability-weighted value rows the same way, each
//      SIMD group over its share of the keys, and adds the SIMD groups'
//      partial rows through threadgroup memory.
// A head with nothing to attend to (every key masked, no sink) outputs zeros:
// sequence_layers' zero_fully_masked.
//
// Order of the keys is irrelevant to the result, which is what lets the KV
// cache be a ring: KVCacheAppend writes the new step into slot (step %
// capacity) and the mask says which slots hold anything.
//
// Layouts (floats; every offset and stride a multiple of 4, headDim a
// multiple of 4 and at most maxHeadDim):
//   query       [heads, headDim] starting at queryOffset
//   keys        key j of head h at keyOffset + j * keyStride + h * headDim
//   values      the same with valueOffset / valueStride
//               (a KV cache [capacity, heads, headDim] has stride heads *
//               headDim; a combined [L, 2, heads, headDim] projection output
//               has stride 2 * heads * headDim and valueOffset heads * headDim)
//   keyValid    [keyCount] floats, nonzero = attend
//   sinkKeys    [heads, headDim] (Sink only)
//   sinkValues  [heads, headDim] (Sink only)
//   queryScale  [headDim] (QueryScale::PerDim only): the per-dimension
//               multiplier, computed once on the host from the checkpoint's
//               per_dim_scale by perDimScaleFactors() below
//   output      [heads, headDim]
//
// Magenta RT's semantics (sequence_layers 0.3, confirmed against the
// reference): the temporal transformer's self- and cross-attention take
// q' = q * q_scale_vec (QueryScale::PerDim with perDimScaleFactors()), SDPA
// scale 1.0, and one sink per head prepended as an always-visible key/value
// position whose key is sink_key / q_scale_vec — so q' . sink_k' = q .
// sink_key; build the sinkKeys buffer with sinkKeysForScaledQuery(). The
// window is the last 41 positions plus the current one: a 42-slot ring
// (keyCount 42) plus the sink, 43 keys. Cross-attention pushes the current
// encoder frame's projected K/V through a ring of its own the same way. The
// depth transformer has no sink and no per-dim scale (scale 1/sqrt(128)),
// a 12-slot cache cleared per frame, and zero_fully_masked.
struct SingleQueryAttention final : ReducingProgram
{
    enum class QueryScale
    {
        None,
        PerDim
    };

    struct Options
    {
        bool sink = false;
        QueryScale queryScale = QueryScale::None;
        // The score buffer's size: keyCount may not exceed it.
        int maxKeys = 64;
        // A multiple of 128 (one quad per lane per 128 dims); headDim at most
        // this.
        int maxHeadDim = 128;
        // Measured on an M4 Max, 8 heads x (42 + sink) keys: 16 SIMD groups
        // x 1 key per step 4.2 us, 8 x 2 5.0 us, 4 x 4 7.5 us; the depth
        // stack's 6 x 12 keys ~3.0 us at 8 or 16 groups.
        int simdGroups = 16;
        int keysPerStep = 1;
        // MLX's bf16 rounding points: the scaled query q * queryScale is a
        // bf16 array (sequence_layers' legacy query scale multiplies in bf16
        // before SDPA), and SDPA's output is cast to bf16. Scores, softmax
        // and the weighted sum stay f32 in between, as in MLX's sdpa_vector.
        bool roundToBFloat16 = false;
    };

    SingleQueryAttention();
    explicit SingleQueryAttention(Options optionsToUse);

    void define() override;

    void dispatchHeads(ComputePass& pass, int heads) { dispatchRows(pass, heads); }

    const Options options;

    Uniform<InputBuffer> query;
    Uniform<InputBuffer> keys;
    Uniform<InputBuffer> values;
    Uniform<InputBuffer> keyValid;
    Uniform<InputBuffer> sinkKeys;
    Uniform<InputBuffer> sinkValues;
    Uniform<InputBuffer> queryScale;
    Uniform<OutputBuffer> output;

    Uniform<UInt> headDim;
    Uniform<UInt> keyCount;
    Uniform<UInt> queryOffset;
    Uniform<UInt> keyOffset;
    Uniform<UInt> keyStride;
    Uniform<UInt> valueOffset;
    Uniform<UInt> valueStride;

    // Multiplies every score (SDPA's scale).
    Uniform<Float> scale;

    // cap * tanh(score / cap) when positive; 0 disables it.
    Uniform<Float> logitCap;

    EACP_SHADER(query,
                keys,
                values,
                keyValid,
                sinkKeys,
                sinkValues,
                queryScale,
                output,
                headDim,
                keyCount,
                queryOffset,
                keyOffset,
                keyStride,
                valueOffset,
                valueStride,
                scale,
                logitCap)
};

// Writes one step's keys and values into a KV cache slot and marks it valid:
//   keyCache[slot * width + i]   = keys[keyOffset + i]
//   valueCache[slot * width + i] = values[valueOffset + i]
//   keyValid[slot] = 1
// for i in [0, width), width = heads * headDim. keys and values may be the
// same buffer (a fused QKV projection's output, at its K and V offsets).
// dispatch(pass, width). The ring position is the host's: slot = step %
// capacity for the temporal window, slot = level for the depth transformer,
// whose cache is cleared (keyValid filled with zeros) at every frame.
// Single-query attention over a windowed KV cache that adds things up in
// exactly the order MLX's sdpa_vector kernel does, so every f32 rounding
// matches and the bf16 output is MLX's bit for bit: what greedy parity with
// the shipped graph needs (its logits tie or sit one bf16 ulp apart often
// enough that a single flipped activation changes the tokens a few frames
// later).
//
// The positions are laid out as sequence_layers hands them to SDPA: [sink if
// any] + window positions, oldest first, the current frame last — a FIFO of
// `window - 1` past frames plus the current one. Position p (after the sink)
// holds the frame of age window - 1 - p, valid when age < available, and
// that frame lives in ring slot (newestSlot + ringSize - age) % ringSize of
// keys / values ([ringSize, width] each, the head at head * 128). The
// temporal stack: window 42, ringSize 42, newestSlot = step % 42, available
// = min(step + 1, 42). The depth stack: window 13, ringSize 12, newestSlot =
// level, available = level + 1.
//
// sdpa_vector, D = 128: 32 SIMD groups of 32 lanes per head; lane l holds
// dims 4l..4l+3; SIMD group g takes positions g, g + 32, ... with its own
// online softmax (score = fma chain over the lane's 4 dims, then simd_sum;
// m' = max(m, s), f = exp(m - m'), e = exp(s - m'), sum = fma(sum, f, e),
// o = fma(o, f, e * v); masked positions skipped); then the groups' states
// combined through threadgroup memory with simd_max / simd_sum, divided by
// the sum and cast to bf16. The query is q * queryScale rounded to bf16 (the
// legacy per-dim scale), SDPA's own scale 1. The division is corrected to
// the correctly rounded quotient, as MLX's kernels are built without fast
// math. One group of 1024 threads per head: dispatchHeads(pass, heads).
struct WindowAttention final : ReducingProgram
{
    struct Options
    {
        bool sink = false;
        // Positions (sink included) at most: 64 -> two per SIMD group.
        int maxPositions = 64;
    };

    WindowAttention();
    explicit WindowAttention(Options optionsToUse);

    void define() override;

    void dispatchHeads(ComputePass& pass, int heads) { dispatchRows(pass, heads); }

    const Options options;

    Uniform<InputBuffer> query;
    Uniform<InputBuffer> keys;
    Uniform<InputBuffer> values;
    Uniform<InputBuffer> sinkKeys;
    Uniform<InputBuffer> sinkValues;
    Uniform<InputBuffer> queryScale;
    Uniform<OutputBuffer> output;

    // The row width of keys / values (heads * 128).
    Uniform<UInt> width;
    Uniform<UInt> window;
    Uniform<UInt> ringSize;
    Uniform<UInt> newestSlot;
    Uniform<UInt> available;

    EACP_SHADER(query,
                keys,
                values,
                sinkKeys,
                sinkValues,
                queryScale,
                output,
                width,
                window,
                ringSize,
                newestSlot,
                available)
};

struct KVCacheAppend final : ComputeProgram
{
    KVCacheAppend();

    void define() override;

    void dispatch(ComputePass& pass, int width);

    Uniform<InputBuffer> keys;
    Uniform<InputBuffer> values;
    Uniform<OutputBuffer> keyCache;
    Uniform<OutputBuffer> valueCache;
    Uniform<OutputBuffer> keyValid;

    Uniform<UInt> width;
    Uniform<UInt> keyOffset;
    Uniform<UInt> valueOffset;
    Uniform<UInt> slot;

    EACP_SHADER(keys, values, keyCache, valueCache, keyValid, width, keyOffset, valueOffset, slot)
};

// The per-dimension query multiplier (q_scale_vec) from a checkpoint's
// per_dim_scale parameter [headDim], as sequence_layers computes it in bf16:
//   q_scale_vec = bf16( bf16(1.442695041 / sqrt(headDim))
//                       * bf16(log1p(exp(bf16(per_dim_scale)))) )
// (1.442695041 = 1 / softplus(0): a zero parameter is plain 1/sqrt(d)). The
// weights file also carries the derived q_scale_vec, which a loader may use
// directly. Used with an SDPA scale of 1.
Vector<float> perDimScaleFactors(const Vector<float>& perDimScale);

// sink_key / q_scale_vec per head, rounded to bf16 as the reference computes
// it: sinkKey is [heads, headDim], scaleVector [headDim].
Vector<float> sinkKeysForScaledQuery(const Vector<float>& sinkKey,
                                     const Vector<float>& scaleVector);
} // namespace MRT::EDSL
