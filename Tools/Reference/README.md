# Reference tooling for the EDSL port of mrt2_small

Python scripts that export the Magenta RealTime `mrt2_small` weights under stable names
and dump reference activations for checking the C++/EDSL port numerically. They run
the upstream MLX model from `build/_deps/magenta-realtime-src` (magenta_rt v3.0.0) on
sequence-layers 0.3 and mlx 0.32.1.

## Setup

```sh
cd Tools/Reference
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/pip install mlx==0.32.1 "sequence-layers[mlx]" numpy safetensors huggingface_hub \
    einops scipy librosa soundfile resampy sentencepiece click ai-edge-litert
```

`magenta_rt` is not pip-installed. `mrt_common.py` adds `build/_deps/magenta-realtime-src`
to `sys.path`, so configure the main CMake build once to fetch it.

Data lives under `$MAGENTA_HOME` (default `~/Documents/Magenta`):

| Path | What |
|---|---|
| `magenta-rt-v3/checkpoints/mrt2_small.safetensors` | HF checkpoint `google/magenta-realtime-2`, revision `mrt2-2.1.0`; downloaded automatically on first use |
| `magenta-rt-v3/mrt2_small.mlxfn`, `mrt2_small_state.safetensors` | shipped graph, used for the parity check only |
| `magenta-rt-v3/resources/spectrostream/encoder.safetensors` | the SpectroStream encoder's own checkpoint (JAX layout; not in `mrt2_small.safetensors`), same HF repo and revision; downloaded on first use |
| `magenta-rt-v3/resources/spectrostream/spectrostream_encoder.mlxfn` | the encoder graph magentart's audio prefill runs (`mrt models init`), used for the parity check only |
| `magenta-rt-v3/edsl/` | outputs of these scripts |

## Usage

```sh
.venv/bin/python export_weights.py     # edsl/mrt2_small_weights.safetensors (+ _q8)
                                       # and edsl/spectrostream_encoder.safetensors
.venv/bin/python export_weights.py --only-encoder
.venv/bin/python make_reference.py     # edsl/reference/*.safetensors + parity.json
.venv/bin/python make_reference.py --source-semantics   # edsl/reference_source_semantics/
.venv/bin/python make_encoder_reference.py   # edsl/reference/encoder_reference.safetensors
```

Each run takes about a minute on the GPU.

## Shipped graph vs. v3.0.0 source

The shipped `mrt2_small.mlxfn` was exported from older code. It differs from the v3.0.0
Python source in two ways that change the LM output:

1. **CFG token offset.** The graph adds 7 to the binned CFG tokens. The source and the
   JAX system add 6 (`cfg.token_offset`). For scales (3, 1, 1) the graph feeds
   `[27, 17, 9]` and the source feeds `[26, 16, 8]`.
2. **Encoder branch mean.** The graph averages the MusicCoCa projection and the
   regular-token mean in f32: `bf16((f32(a) + f32(b)) / 2)`. sequence-layers 0.3 averages
   in bf16: `(a + b) / 2`.

By default `make_reference.py` reproduces the shipped graph:
`mrt_common.apply_mlxfn_compat()` patches item 2, and `conditioning_block(..., mlxfn_compat=True)`
handles item 1. With both, Python matches the `.mlxfn` bit-exactly (see `parity.json`).
Without them, greedy audio differs by up to 23120 int16.

The C++ port should implement the shipped behaviour: CFG offset +7 and the f32 mean.

Other differences between the graph and the source do not change any numbers:

| Item | Shipped graph | v3.0.0 source |
|---|---|---|
| `per_dim_scale` | stored as f32 | stored as bf16 |
| Codec state | per group | batched |
| Mask propagation | 26 extra mask convolutions | none |

The legacy query scale casts `per_dim_scale` to bf16 anyway, which is why the first
row is harmless.

## Weight file spec (`mrt2_small_weights.safetensors`)

All linear weights are `[out, in]`, computing `y = x @ W.T (+ b)`.

| Prefix | Dtype |
|---|---|
| LM (`encoder.*`, `decoder.*`, `temporal.*`, `depth.*`) | bf16 |
| Codec (`codec.*`) | f32 |

The safetensors metadata holds `format`, `quantized`, layout notes and a `config` JSON.

### Encoder

| Name | Shape | Notes |
|---|---|---|
| `encoder.mulan_embedding.weight` | [12372, 768] | row = level*1031 + id, for the 12 MusicCoCa ids |
| `encoder.mulan_proj.weight` | [256, 768] | no bias |
| `encoder.regular_embedding.weight` | [1536, 256] | 132 channels with offsets cumsum([11]*128 + [9, 47, 47, 15]) |
| `encoder.ln.scale`, `encoder.ln.bias` | [256] | LayerNorm in f32, eps 1e-6 |

Encoder input is 144 int32 ids, in this order:

- 12 MusicCoCa ids (raw + 7, or 6 when masked)
- 128 notes (raw + 7)
- 1 drums (raw + 7)
- CFG bins for musiccoca, notes and drums, with the offset described above

Computation:

```
a = (sum_l mulan_emb[id_l + l*1031]) @ proj.T
r = mean_f32(reg_emb[id_c + off_c])
x = LN(bf16((a + r) / 2))
```

### Decoder embedding

`decoder.embedding.weight` [12294, 1024]. Rows are unique token ids:
`id = 6 + level*1024 + code`.

- The temporal input is `mean_f32_l(emb[id_l]) * 32` over the previous frame's 12 ids.
  The first frame uses SOS row 0.
- The depth input for level l > 0 is `emb[sample_{l-1}] * 32`.

### Temporal stack

12 layers under `temporal.layers.{i}`. Each layer has three sublayers:
`self_attn`, `cross_attn` and `ffn`.

Every sublayer computes `x + post_norm(f(pre_norm(x)))`.

- Norms are RMSNorm with eps 1e-6 and weight `scale` (not 1 + scale).
- There are no positional embeddings.

Attention tensors, under `.{self_attn,cross_attn}`:

| Name | Shape | Notes |
|---|---|---|
| `pre_norm.scale`, `post_norm.scale` | [1024] | |
| `q.weight` | [1024, 1024] | |
| `k.weight`, `v.weight` | [1024, 1024] self; [1024, 256] cross | cross-attention keys come from the encoder output |
| `out.weight` | [1024, 1024] | in = heads*128 |
| `per_dim_scale` | [128] | raw |
| `q_scale_vec` | [128] | derived, see below |
| `sink_key`, `sink_value` | [8, 128] | |

8 heads of dimension 128. Both attentions keep 41 past positions plus the current one,
plus 1 sink (43 keys).

FFN tensors, under `.ffn`:

| Name | Shape |
|---|---|
| `pre_norm.scale`, `post_norm.scale` | [1024] |
| `fc1.weight` | [4096, 1024] |
| `fc1.bias` | [4096] |
| `fc2.weight` | [1024, 4096] |
| `fc2.bias` | [1024] |

The FFN activation is tanh-approximate GELU.

Query scale (legacy numerics; every step in bf16):

```
q_scale_vec = bf16(1.442695041 / sqrt(128)) * log1p(exp(bf16(per_dim_scale)))
q' = q * q_scale_vec
sink_k' = sink_key / q_scale_vec
SDPA(q', [sink_k'; K], [sink_v; V], scale=1.0)
```

The sink is always visible.

### Depth

| Name | Shape | Notes |
|---|---|---|
| `depth.in_proj.weight` | [768, 1024] | |
| `depth.layers.{0,1}.self_attn.*` | | same layout as temporal attention with 6 heads of 128; no sinks; `zero_fully_masked`; past 12 |
| `depth.layers.{0,1}.ffn.*` | | fc1 [3072, 768], fc2 [768, 3072] |
| `depth.final_ln.scale`, `depth.final_ln.bias` | [768] | LayerNorm |
| `depth.to_logits.weight` | [12294, 768] | |
| `depth.to_logits.bias` | [12294] | |

Logits are soft-capped to `30 * tanh(x / 30)` in bf16, *before* the cast to
f32, with every operation rounded to bf16 as MLX stores it:
`r(r(tanh(r(x / 30))) * 30)`, where `x = r(r(x @ W^T) + b)` and `r` rounds to
bf16. Only then are they cast to f32 for sampling.

### Codec

f32. Conv weights are `[out, kT, kF, in]`, with a `.bias` of shape [out].

| Name | Notes |
|---|---|
| `codec.rvq.codebooks` | [64, 1024, 256]; uses levels 0..11; the embedding is a sum over levels |
| `codec.input.conv1x1_first`, `codec.input.conv1x1_b1`, `codec.input.conv1x1_b2` | |
| `codec.input_unit.conv_a`, `codec.input_unit.conv` | 3x3 |
| `codec.decoder_{0..6}.convT` | transpose conv |
| `codec.decoder_{0..6}.conv` | 3x3 |
| `codec.decoder_{0,1,4,6}.shortcut` | 1x1 |
| `codec.output.conv` | [2, 7, 7, 64] |

The convT layout is the MLX one:
`y[t*s + i, f*s + j, o] += W[o, i, j, c] * x[t, f, c]`, with no kernel flip. Groups 0 and 1
(channels 0:512 for left and 512:1024 for right) of decoder_1 onward share these weights.
See the report for the step semantics.

### q8 variant (`mrt2_small_weights_q8.safetensors`)

Same names. Every quantized matrix `<name>` is replaced by three tensors:

| Tensor | Dtype | Shape |
|---|---|---|
| `<name>.weight` | uint8 | [out, in] |
| `<name>.scales` | bf16 | [out, in/64] |
| `<name>.biases` | bf16 | [out, in/64] |

The `<name>.bias` (additive bias) tensor is kept. To dequantize, use `w = scales * q + biases`
per group of 64 along `in`.

The uint8 view is byte-identical to MLX's uint32 packing: 4 values per word, little-endian.
`mx.view(w, mx.uint32)` gives the arrays `mx.quantized_matmul` expects.

Quantized matrices:

- Encoder: `encoder.mulan_embedding`, `encoder.mulan_proj`
- Decoder: `decoder.embedding`
- Attention: q/k/v/out of all attention layers
- FFN: fc1/fc2 of all layers
- Depth: `depth.in_proj`, `depth.to_logits`

The shipped graph fuses self-attention q|k|v row-wise; they are split here.

Not quantized:

- `encoder.regular_embedding`
- all norms
- per_dim_scale and sinks
- the codec

## Encoder weight file (`spectrostream_encoder.safetensors`)

The SpectroStream encoder audio prefill needs, f32, 256-byte aligned like the
others. Conv weights are `[out, kT, kF, in]` with a `.bias` of `[out]`, all under
`codec.encoder.`:

| Name | Shape | Notes |
|---|---|---|
| `base_conv` | [32, 7, 7, 2] | per group: group c is audio channel c's (re, im) |
| `encoder_{k}.conv` | [C, 3, 3, C] | k = 0..6, C = 32 64 64 128 128 128 512 |
| `encoder_{k}.conv_a` | [C', kT, kF, C] | kernel max(3, 2s) for strides (1,2) (1,2) (1,3) (1,2) (1,2) (2,2) (2,1); C' = 64 64 128 128 128 256 256 |
| `encoder_{0,2,5,6}.shortcut` | [C', 1, 1, C] | after the average pool |
| `bottleneck.conv`, `bottleneck.conv_a` | [256, 3, 3, 256] | identity shortcut |
| `output.conv1x1_last` | [256, 1, 1, 1280] | |
| `output.conv1x1_b1`, `output.conv1x1_b2` | [1280, 1, 1, 1280], [256, 1, 1, 1280] | |
| `rvq.codebooks` | [12, 1024, 256] | the first 12 levels of `codec.rvq.codebooks` |

Computation (`make_encoder_reference.py`'s `spec_encode`, which the C++ port follows):

```
STFT: frame t = samples [480t, 480t + 960) (zeros past the end), periodic Hann,
      rfft 960, Nyquist dropped -> [2 groups, T, 480, (re, im)]
x = base_conv(x)
unit(x) = conv_a(elu(conv(elu(x)))) + shortcut(x),
          shortcut = conv1x1(avgpool_s(x)) (either part only where present)
encoder_0..5 per group (shared weights), then the groups' channels concatenated,
encoder_6, bottleneck, flatten frequency-major (5 x 256),
emb = conv1x1_last(x) + b2(elu(b1(elu(x))))
RVQ per level: argmin_j (|r|^2 - 2 r.E_j) + |E_j|^2, r -= E_code
```

Every conv is 'semicausal' in time (kernel k at stride s reads k - s frames
before its first output's) and SpectroStream-padded in frequency
(`pad = max(k - s, 0)`, split `(pad // 2, pad - pad // 2)`).

## Reference files (`edsl/reference/`)

### `encoder_reference.safetensors`

A 12 s clip (300 frames of a sampled q8 run, T = 1.3, top_k = 40, played level
`int16 / 32768`) encoded by the spec above. The spec, sequence_layers'
`waveform_to_codes_layer.layer()` (on the clip and on the clip padded to 28 s)
and the shipped `spectrostream_encoder.mlxfn` give identical codes for all 300
frames; the metadata's `report` has the numbers.

| Name | Shape | What |
|---|---|---|
| `audio` | [576000, 2] | the clip |
| `tap.stft` | [2, 64, 480, 2] | the first 64 STFT frames, per group |
| `tap.base_conv`, `tap.encoder_{0..4}` | [2, 64, F, C] | |
| `tap.encoder_5` | [2, 32, 5, 256] | |
| `tap.encoder_6`, `tap.bottleneck` | [1, 16, 5, 256] | |
| `embedding` | [300, 256] | |
| `codes` | [300, 12] | the spec's |
| `codes_mlxfn` | [300, 12] | the shipped graph's |

The other files below come from `make_reference.py`. `mx.load()` or any
safetensors reader works. All its runs use:

- MusicCoCa tokens `[679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981]`
- CFG scales (3, 1, 1)
- notes and drums masked

Every run uses step mode with batch size 1.

### `codec_reference.safetensors`

50 frames of real tokens from a sampled q8 run (T = 1.3, top_k = 40).

| Name | Shape | What |
|---|---|---|
| `codec.codes` | [50, 12] | codec codes |
| `codec.rvq_embedding` | [50, 1, 1, 256] | RVQ embedding |
| `codec.input.out`, `codec.reshape.out`, `codec.input_unit.out`, `codec.decoder_0.out` | first 6 frames | per-layer outputs |
| `codec.decoder_{1..6}.out_batched`, `codec.output.out_batched` | first 6 frames | axis 1 = group (L, R) |
| `codec.grouped.out` | first 6 frames | |
| `codec.lookahead.out`, `codec.lookahead.out.mask` | first 6 frames | frame 0 is fully masked |
| `codec.istft.out`, `codec.audio_f32` | [50, 1920, 2] | f32 audio |
| `codec.audio_int16`, `codec.int16.out` | [50, 1920, 2] | int16 audio |

### `lm_greedy_q8.safetensors` and `lm_greedy_bf16.safetensors`

20 greedy frames (temperature 0, top_k 1).

| Name | What |
|---|---|
| `conditioning_ids` | |
| `encoder.out(.input)` | per frame |
| `temporal.out(.input)` | per frame |
| `temporal.layers.{0..11}.out` | first 3 frames |
| `temporal.layers.0.{self_attn,cross_attn,ffn}_residual_out` | first 3 frames |
| `depth.input` | [20, 12, 1024] |
| `depth.hidden` | [20, 12, 768] |
| `depth.logits_window` | [20, 12, 1024]; softcapped f32 logits over the level's 1024-wide window |
| `tokens.unique_all` | [20, 12] |
| `tokens.codes_all` | [20, 12] |
| `audio_int16` | |

### `lm_greedy_long_q8.safetensors`

Written with `--lm-frames N` (e.g. 120, well past the temporal stack's
42-frame KV window wrapping): the same conditioning and greedy sampling as
`lm_greedy_q8`, N frames, no captures. Its metadata holds
`audio_int16_python_q8_vs_mlxfn`, the run checked against the shipped graph.
`--only-long` writes just this file.

| Name | What |
|---|---|
| `conditioning_ids` | |
| `tokens.unique_all`, `tokens.codes_all` | [N, 12] |
| `audio_int16` | [N, 1920, 2] |

### `parity.json`

Diff statistics between Python and the shipped `.mlxfn`.
