"""Export mrt2_small weights with stable names for the C++ EDSL port.

Writes (under $MAGENTA_HOME/magenta-rt-v3/edsl/):

  mrt2_small_weights.safetensors      unquantized: LM bf16, codec f32
  mrt2_small_weights_q8.safetensors   LM matrices 8-bit affine (group 64) exactly
                                      as magenta_rt.mlx.quantize_model produces
                                      them for the shipped .mlxfn; everything
                                      else identical to the unquantized file.

The tensors are taken from the Python MLX model *after* magenta_rt's own
loader (load_weights.py: JAX checkpoint -> MLX layouts, LM cast to bf16), so
they are bit-identical to what the exported graph captures. See README.md for
the naming / layout spec and the formulas.

Both files are written with every tensor 256-byte aligned from the start of
the file (header padded with spaces; any gap between tensors covered by a
`__padding__.N` U8 tensor, which readers skip), so the C++ loader binds
tensors straight out of one memory-mapped buffer. See save_aligned_safetensors.

Usage:
  .venv/bin/python export_weights.py [--checkpoint PATH] [--out-dir DIR]
"""

import argparse
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

import mrt_common as C


# ---------------------------------------------------------------------------
# Module locators (paths into the MagentaRTSampler module tree)
# ---------------------------------------------------------------------------

def _inner(layer):
  inner = getattr(layer, 'inner', None)
  return inner if inner is not None else layer


def _temporal_blocks(df):
  return df.decoder.temporal_body.layers[0].layers  # 12 x Serial(self, cross, ffn)


def _depth_blocks(df):
  return df.decoder.depth_body.layers[1].layers  # 2 x Serial(self, identity, ffn)


def _q_scale_vec(pds_bf16, units_per_head=128):
  """per_dim_scale -> query scale vector, MLX legacy numerics (bf16 ops).

  sequence_layers/mlx/_src/attention.py:_query_scale_vector(legacy=True):
    (1.442695041 * (1/sqrt(128))) * log1p(exp(pds))   (every op in bf16)
  """
  q_scale = 1.0 / float(np.sqrt(units_per_head))
  pds = pds_bf16.astype(mx.bfloat16)
  return (1.442695041 * q_scale) * mx.log1p(mx.exp(pds))


class Collector:
  def __init__(self):
    self.t = {}

  def add(self, name, arr):
    assert name not in self.t, name
    self.t[name] = mx.contiguous(arr)


def _add_linear_f(c, name, weight_out_in, bias=None):
  c.add(f'{name}.weight', weight_out_in)
  if bias is not None:
    c.add(f'{name}.bias', bias)


def _add_linear_q(c, name, qw_u32, scales, biases, bias=None):
  # MLX packs 8-bit values 4 per uint32, little-endian: element j of a row is
  # byte j of the row's packed buffer. A uint8 view is therefore [out, in].
  rows = qw_u32.shape[0]
  w8 = mx.view(qw_u32, mx.uint8).reshape(rows, -1)
  c.add(f'{name}.weight', w8)
  c.add(f'{name}.scales', scales)
  c.add(f'{name}.biases', biases)
  if bias is not None:
    c.add(f'{name}.bias', bias)


def _dense(c, name, dense_layer, quantized):
  lin = _inner(dense_layer).linear
  bias = lin['bias'] if 'bias' in lin else None
  if quantized and 'scales' in lin:
    _add_linear_q(c, name, lin['weight'], lin['scales'], lin['biases'], bias)
  else:
    _add_linear_f(c, name, lin['weight'], bias)


def _einsum_out(c, name, layer, quantized):
  layer = _inner(layer)
  if quantized and getattr(layer, 'q_weight', None) is not None:
    _add_linear_q(c, name, layer.q_weight, layer.q_scales, layer.q_biases)
  else:
    d, n, h = layer.kernel.shape
    c.add(f'{name}.weight', layer.kernel.reshape(d, n * h))
  if getattr(layer, 'bias', None) is not None:
    c.add(f'{name}.bias', layer.bias)


def _attention(c, prefix, residual, quantized, cross):
  layers = residual.layers
  pre_norm, attn, out, _, post_norm = layers[0], _inner(layers[1]), layers[2], layers[3], layers[4]
  hd = attn.config.num_heads * attn.config.units_per_head
  c.add(f'{prefix}.pre_norm.scale', pre_norm.scale)
  c.add(f'{prefix}.post_norm.scale', post_norm.scale)
  pds = attn.per_dim_scale
  c.add(f'{prefix}.per_dim_scale', pds)
  c.add(f'{prefix}.q_scale_vec', _q_scale_vec(pds, attn.config.units_per_head))
  if attn.sink_key_embeddings is not None:
    c.add(f'{prefix}.sink_key', attn.sink_key_embeddings.reshape(attn.sink_key_embeddings.shape[-2:]))
    c.add(f'{prefix}.sink_value', attn.sink_value_embeddings.reshape(attn.sink_value_embeddings.shape[-2:]))

  if quantized and getattr(attn, 'qkv_proj_qw', None) is not None:
    qw, qs, qb = attn.qkv_proj_qw, attn.qkv_proj_qs, attn.qkv_proj_qb
    for i, nm in enumerate(('q', 'k', 'v')):
      _add_linear_q(c, f'{prefix}.{nm}', qw[i * hd:(i + 1) * hd],
                    qs[i * hd:(i + 1) * hd], qb[i * hd:(i + 1) * hd])
  elif quantized and getattr(attn, 'q_proj_qw', None) is not None:
    _add_linear_q(c, f'{prefix}.q', attn.q_proj_qw, attn.q_proj_qs, attn.q_proj_qb)
    for i, nm in enumerate(('k', 'v')):
      _add_linear_q(c, f'{prefix}.{nm}', attn.kv_proj_qw[i * hd:(i + 1) * hd],
                    attn.kv_proj_qs[i * hd:(i + 1) * hd],
                    attn.kv_proj_qb[i * hd:(i + 1) * hd])
  else:
    # sequence_layers stores q_proj [in, H*D] and kv_proj [in, 2*H*D] (k | v).
    c.add(f'{prefix}.q.weight', attn.q_proj.T)
    c.add(f'{prefix}.k.weight', attn.kv_proj[:, :hd].T)
    c.add(f'{prefix}.v.weight', attn.kv_proj[:, hd:].T)
  _einsum_out(c, f'{prefix}.out', out, quantized)


def _ffn(c, prefix, residual, quantized):
  l = residual.layers
  c.add(f'{prefix}.pre_norm.scale', l[0].scale)
  _dense(c, f'{prefix}.fc1', l[1], quantized)
  _dense(c, f'{prefix}.fc2', l[3], quantized)
  c.add(f'{prefix}.post_norm.scale', l[5].scale)


def _embedding(c, name, emb_layer, quantized):
  emb_layer = _inner(emb_layer)
  if quantized and getattr(emb_layer, 'q_weight', None) is not None:
    _add_linear_q(c, name, emb_layer.q_weight, emb_layer.q_scales, emb_layer.q_biases)
  else:
    c.add(f'{name}.weight', emb_layer.embedding)


def collect_lm(sampler, quantized):
  c = Collector()
  df = sampler.depthformer
  enc = df.encoder.body.layers
  par = enc[0]
  mulan = par.layers[0].layers[1]  # Serial(offset, Embedding, sum, Dense)
  _embedding(c, 'encoder.mulan_embedding', mulan.layers[1], quantized)
  _dense(c, 'encoder.mulan_proj', mulan.layers[3], quantized)
  c.add('encoder.regular_embedding.weight', par.layers[1].layers[1].embedding)
  ln = enc[3]
  c.add('encoder.ln.scale', ln.scale)
  c.add('encoder.ln.bias', ln.bias)

  _embedding(c, 'decoder.embedding', df.decoder.embedder.layers[0], quantized)

  for i, blk in enumerate(_temporal_blocks(df)):
    _attention(c, f'temporal.layers.{i}.self_attn', blk.layers[0], quantized, cross=False)
    _attention(c, f'temporal.layers.{i}.cross_attn', blk.layers[1], quantized, cross=True)
    _ffn(c, f'temporal.layers.{i}.ffn', blk.layers[2], quantized)

  db = df.decoder.depth_body.layers
  _dense(c, 'depth.in_proj', db[0], quantized)
  for i, blk in enumerate(_depth_blocks(df)):
    _attention(c, f'depth.layers.{i}.self_attn', blk.layers[0], quantized, cross=False)
    _ffn(c, f'depth.layers.{i}.ffn', blk.layers[2], quantized)
  c.add('depth.final_ln.scale', db[2].scale)
  c.add('depth.final_ln.bias', db[2].bias)
  _dense(c, 'depth.to_logits', db[3], quantized)
  return c.t


def _conv(c, name, conv_layer):
  conv_layer = _inner(conv_layer)
  c.add(f'{name}.weight', conv_layer.kernel)  # [out, kT, kF, in]
  c.add(f'{name}.bias', conv_layer.bias)


def _residual_unit(c, prefix, unit):
  """conv2d_residual_unit(transposed=True): body [act+convT|conv3x3_a, act+conv3x3]."""
  body = unit.layers
  first = body[0].layers[1]  # Serial(Elu, conv)
  if type(_inner(first)).__name__ == 'Conv2DTranspose':
    _conv(c, f'{prefix}.convT', first)
  else:
    _conv(c, f'{prefix}.conv_a', first)
  _conv(c, f'{prefix}.conv', body[1].layers[1])
  sc = unit.shortcut_layer.layers
  for l in sc:
    if type(l).__name__ == 'Serial':  # conv1x1 wrapper
      _conv(c, f'{prefix}.shortcut', l.layers[0])


def collect_codec(sampler):
  c = Collector()
  ss = sampler.spectrostream
  c.add('codec.rvq.codebooks', ss.quantizer.embedding)
  d = ss.decoder.layers
  inp = d[1]
  _conv(c, 'codec.input.conv1x1_first', inp.layers[0].layers[0])
  _conv(c, 'codec.input.conv1x1_b1', inp.shortcut_layer.layers[0].layers[0])
  _conv(c, 'codec.input.conv1x1_b2', inp.shortcut_layer.layers[2].layers[0])
  _residual_unit(c, 'codec.input_unit', d[3])
  _residual_unit(c, 'codec.decoder_0', d[4])
  child = d[5].child_layer.layers
  for i in range(6):
    _residual_unit(c, f'codec.decoder_{i + 1}', child[i])
  _conv(c, 'codec.output.conv', child[6].layers[1].layers[0])
  return c.t


ENCODER_LEVELS = 12  # RVQ levels the encoder file carries: the ones mrt2 uses


def encoder_modules(ss):
  """The encoder's convolutions by their export names, in network order.

  spectrostream_encoder_config (modeling.py:508-714) with channel_splits=2 and
  channel_recombo_block=-2: base_conv_first and encoder_0..5 inside
  BatchedParallelChannels (weights shared by the two groups), then encoder_6,
  bottleneck and output_convs on the concatenated channels. Every residual
  unit's body is [Elu, conv2d_3x3] then [Elu, conv2d_KxK_a]; its shortcut an
  AveragePooling2D when strided, then a conv1x1 when the channels change.
  """
  def by_name(layers):
    return {getattr(l.config, 'name', None): l for l in layers}

  enc = ss.encoder.layers
  inner = by_name(enc[0].child_layer.layers)
  outer = by_name(enc)
  convs = {'base_conv': _inner(inner['base_conv_first'].layers[0])}
  units = [(f'encoder_{k}', inner.get(f'encoder_{k}') or outer.get(f'encoder_{k}'))
           for k in range(7)]
  units.append(('bottleneck', outer['bottleneck']))
  for name, unit in units:
    body = unit.layers
    convs[f'{name}.conv'] = _inner(body[0].layers[1])
    convs[f'{name}.conv_a'] = _inner(body[1].layers[1])
    for l in unit.shortcut_layer.layers:
      if type(l).__name__ == 'Serial':  # conv1x1 wrapper
        convs[f'{name}.shortcut'] = _inner(l.layers[0])
  out = outer['output_convs']
  convs['output.conv1x1_last'] = _inner(out.layers[0].layers[0])
  sc = [l for l in out.shortcut_layer.layers if type(l).__name__ == 'Serial']
  convs['output.conv1x1_b1'] = _inner(sc[0].layers[0])
  convs['output.conv1x1_b2'] = _inner(sc[1].layers[0])
  for name, conv in convs.items():
    assert type(conv).__name__ == 'Conv2D', (name, type(conv).__name__)
  return convs


def collect_encoder(ss):
  c = Collector()
  for name, conv in encoder_modules(ss).items():
    c.add(f'codec.encoder.{name}.weight', conv.kernel)  # [out, kT, kF, in]
    c.add(f'codec.encoder.{name}.bias', conv.bias)
  c.add('codec.encoder.rvq.codebooks', ss.quantizer.embedding[:ENCODER_LEVELS])
  return c.t


def encoder_metadata():
  return {
      'format': 'spectrostream-encoder-edsl-weights',
      'version': '1',
      'source': f'{C.HF_REPO}@{C.HF_REVISION} resources/spectrostream/encoder.safetensors '
                '(encoder) and checkpoints/mrt2_small.safetensors (RVQ codebooks), via '
                'magenta_rt v3.0.0 mlx spectrostream/load_weights.py',
      'conv_layout': '[out, kT, kF, in] (MLX conv2d OHWI; T=time, F=frequency)',
      'config': json.dumps({
          'stft_frame': 960, 'stft_hop': 480, 'fft': 960, 'bins': 480, 'window': 'hann periodic',
          'time_padding': 'stft reverse_causal, convs semicausal',
          'groups': 2, 'base_conv': [32, 7, 7],
          'ratios': [[1, 2], [1, 2], [1, 3], [1, 2], [1, 2], [2, 2], [2, 1]],
          'channels': [64, 64, 128, 128, 128, 256, 256],
          'features': 256, 'rvq_levels': ENCODER_LEVELS, 'codebook_size': 1024,
      }),
  }


def export_encoder(checkpoint, out_dir):
  ss = C.build_spectrostream(checkpoint=Path(checkpoint))
  tensors = collect_encoder(ss)
  enc_bytes = sum(v.nbytes for v in C.named_arrays(ss.encoder).values())
  out_bytes = sum(v.nbytes for k, v in tensors.items() if '.rvq.' not in k)
  print(f'  encoder arrays: {enc_bytes:,} B, exported: {out_bytes:,} B')
  if enc_bytes != out_bytes:
    raise RuntimeError('exported tensors do not cover the encoder exactly')
  path = Path(out_dir) / C.EDSL_ENCODER.name
  pads = save_aligned_safetensors(path, tensors, encoder_metadata())
  print(f'wrote {path} ({len(tensors)} tensors, {pads} padding)')


def _check_complete(sampler, lm, codec, quantized):
  """Every array captured by the graph must be represented exactly once."""
  model_bytes = sum(v.nbytes for v in C.named_arrays(sampler).values())
  derived = sum(v.nbytes for k, v in lm.items() if k.endswith('q_scale_vec'))
  out_bytes = sum(v.nbytes for v in lm.values()) + sum(v.nbytes for v in codec.values()) - derived
  print(f'  model arrays: {model_bytes:,} B, exported (excl. derived): {out_bytes:,} B')
  if model_bytes != out_bytes:
    raise RuntimeError('exported tensors do not cover the model exactly')


def metadata(quantized):
  meta = {
      'format': 'mrt2_small-edsl-weights',
      'version': '1',
      'source': 'google/magenta-realtime-2@mrt2-2.1.0 checkpoints/mrt2_small.safetensors, '
                'via magenta_rt v3.0.0 mlx load_weights.py',
      'quantized': 'q8_affine_g64' if quantized else 'none',
      'linear_layout': '[out, in] row-major (y = x @ W.T + b)',
      'conv_layout': '[out, kT, kF, in] (MLX conv2d OHWI; T=time, F=frequency)',
      'config': json.dumps({
          'encoder': {'model_dims': 256, 'mulan_levels': 12, 'mulan_per_level_vocab': 1031,
                      'mulan_dim': 768, 'regular_channels': 132},
          'temporal': {'layers': 12, 'd': 1024, 'heads': 8, 'head_dim': 128, 'ffn': 4096,
                       'self_attn_past': 41, 'cross_attn_past': 41, 'sinks': 1},
          'depth': {'layers': 2, 'd': 768, 'heads': 6, 'head_dim': 128, 'ffn': 3072,
                    'past': 12, 'vocab': 12294, 'codebooks': 12, 'codebook_size': 1024,
                    'reserved_tokens': 6, 'soft_cap': 30.0},
          'codec': {'rvq_levels_used': 12, 'embedding_dim': 256, 'stft_frame': 960,
                    'stft_hop': 480, 'fft': 960, 'samples_per_frame': 1920, 'channels': 2},
          'norm_eps': 1e-6, 'token_offset': 7,
      }),
  }
  return meta


# ---------------------------------------------------------------------------
# Aligned safetensors writer
# ---------------------------------------------------------------------------

# Every tensor starts on a multiple of this many bytes from the start of the
# file, so a reader can map the file once and bind each tensor in place
# (Metal / D3D12 / Vulkan buffer offsets need 4..256-byte alignment; 256 covers
# them all). mx.save_safetensors packs tensors back to back after a header of
# whatever length, which leaves every offset misaligned.
ALIGNMENT = 256

# Names of the filler tensors the writer inserts where an alignment gap would
# otherwise be. The format forbids holes in the data section ("the byte buffer
# needs to be entirely indexed"), so a gap is covered by a U8 tensor of zeros
# rather than left unindexed; that keeps the file valid for every strict
# reader (the safetensors library included). Readers skip names with this
# prefix. Tensors are ordered so they are rarely needed: all tensors whose
# size is a multiple of ALIGNMENT first, the rest after, largest first.
PADDING_PREFIX = '__padding__.'

_DTYPE_NAMES = {
    mx.float32: 'F32', mx.float16: 'F16', mx.bfloat16: 'BF16',
    mx.uint8: 'U8', mx.uint16: 'U16', mx.uint32: 'U32', mx.uint64: 'U64',
    mx.int8: 'I8', mx.int16: 'I16', mx.int32: 'I32', mx.int64: 'I64', mx.bool_: 'BOOL',
}


def _raw_bytes(arr):
  """The array's bytes, row-major, exactly as mx.save_safetensors writes them."""
  arr = mx.contiguous(arr)
  flat = arr.reshape(-1)
  if flat.size == 0:
    return b''
  return np.array(flat.view(mx.uint8), copy=False).tobytes()


def save_aligned_safetensors(path, tensors, metadata):
  """Writes a safetensors file with every tensor ALIGNMENT-aligned.

  Writes to a temporary name next to `path` and renames it over `path`
  (atomic on one file system), so a reader never sees a half-written file.
  """
  path = Path(path)
  names = list(tensors)
  aligned = [n for n in names if tensors[n].nbytes % ALIGNMENT == 0]
  ragged = sorted((n for n in names if tensors[n].nbytes % ALIGNMENT != 0),
                  key=lambda n: (-tensors[n].nbytes, n))

  header = {'__metadata__': dict(metadata)}
  layout = []  # (name, bytes count, source name or None for padding)
  offset = 0
  pads = 0

  for name in aligned + ragged:
    gap = (-offset) % ALIGNMENT
    if gap:
      pad = f'{PADDING_PREFIX}{pads}'
      pads += 1
      header[pad] = {'dtype': 'U8', 'shape': [gap], 'data_offsets': [offset, offset + gap]}
      layout.append((pad, gap, None))
      offset += gap
    arr = tensors[name]
    header[name] = {'dtype': _DTYPE_NAMES[arr.dtype], 'shape': list(arr.shape),
                    'data_offsets': [offset, offset + arr.nbytes]}
    layout.append((name, arr.nbytes, name))
    offset += arr.nbytes

  # The header is padded with spaces (which the format allows) so the data
  # section, and with it every offset above, starts on the alignment.
  text = json.dumps(header, separators=(',', ':')).encode('utf-8')
  text += b' ' * ((-(8 + len(text))) % ALIGNMENT)

  temporary = path.with_name(path.name + '.writing')
  with open(temporary, 'wb') as f:
    f.write(len(text).to_bytes(8, 'little'))
    f.write(text)
    for name, count, source in layout:
      data = bytes(count) if source is None else _raw_bytes(tensors[source])
      assert len(data) == count, name
      f.write(data)
    f.flush()
    os.fsync(f.fileno())
  os.replace(temporary, path)
  return pads


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--checkpoint', default=str(C.CHECKPOINT))
  ap.add_argument('--out-dir', default=str(C.EDSL_DIR))
  ap.add_argument('--no-q8', action='store_true')
  ap.add_argument('--no-encoder', action='store_true',
                  help='Skip spectrostream_encoder.safetensors (audio prefill).')
  ap.add_argument('--only-encoder', action='store_true',
                  help='Write only spectrostream_encoder.safetensors.')
  args = ap.parse_args()
  out = Path(args.out_dir)
  out.mkdir(parents=True, exist_ok=True)

  if not args.no_encoder:
    export_encoder(args.checkpoint, out)
  if args.only_encoder:
    return

  sampler, _ = C.build_sampler(quantize_bits=None, checkpoint=Path(args.checkpoint))
  lm = collect_lm(sampler, quantized=False)
  codec = collect_codec(sampler)
  _check_complete(sampler, lm, codec, False)
  path = out / 'mrt2_small_weights.safetensors'
  pads = save_aligned_safetensors(path, {**lm, **codec}, metadata(False))
  print(f'wrote {path} ({len(lm) + len(codec)} tensors, {pads} padding)')

  if not args.no_q8:
    from magenta_rt.mlx.export import make_arrays_contiguous
    from magenta_rt.mlx.quantize import quantize_model
    quantize_model(sampler, group_size=64, bits=8)
    make_arrays_contiguous(sampler)
    lmq = collect_lm(sampler, quantized=True)
    codecq = collect_codec(sampler)
    # Byte count: uint8 view of the packed uint32 is the same size.
    _check_complete(sampler, lmq, codecq, True)
    path = out / 'mrt2_small_weights_q8.safetensors'
    pads = save_aligned_safetensors(path, {**lmq, **codecq}, metadata(True))
    print(f'wrote {path} ({len(lmq) + len(codecq)} tensors, {pads} padding)')


if __name__ == '__main__':
  main()
