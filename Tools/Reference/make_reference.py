"""Deterministic reference data for validating the C++ EDSL port of mrt2_small.

Runs the Python MLX model (magenta_rt.mlx, not the .mlxfn) in streaming step
mode and records intermediate tensors. Also cross-checks the Python model
against the shipped mrt2_small.mlxfn via mx.import_function.

Outputs (under $MAGENTA_HOME/magenta-rt-v3/edsl/reference/):
  codec_reference.safetensors   SpectroStream decode of 50 real token frames
  lm_greedy_q8.safetensors      greedy LM run, 8-bit model (== shipped graph)
  lm_greedy_bf16.safetensors    greedy LM run, unquantized bf16 LM
  lm_greedy_long_q8.safetensors with --lm-frames N: tokens and audio of an
                                N-frame greedy 8-bit run (no captures)
  parity.json                   Python-vs-.mlxfn parity numbers and run info
See README.md (this directory) for what every tensor is.

Usage:
  .venv/bin/python make_reference.py [--frames-codec 50] [--frames-lm 20]
                                     [--capture-frames 3] [--skip-bf16]
                                     [--skip-mlxfn] [--lm-frames 120 [--only-long]]
"""

import argparse
import functools
import json
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np

import mrt_common as C

# "disco funk" MusicCoCa RVQ tokens, hard-coded in magenta_rt/mlx/export.py.
MUSICCOCA_TOKENS = [679, 132, 480, 389, 160, 1010, 254, 533, 156, 85, 874, 981]
CFG_SCALES = (3.0, 1.0, 1.0)  # musiccoca, notes, drums (float, binned to tokens)
SAMPLED_TEMPERATURE = 1.3
SAMPLED_TOP_K = 40


# ---------------------------------------------------------------------------
# Instrumentation
# ---------------------------------------------------------------------------

class Recorder:
  """Records per-frame tensors. rec[name][frame] = array (last write wins)."""

  def __init__(self):
    self.frame = -1
    self.enabled = False
    self.data = defaultdict(dict)
    self.lists = defaultdict(lambda: defaultdict(list))

  def put(self, name, arr):
    if self.enabled:
      self.data[name][self.frame] = arr

  def append(self, name, arr):
    if self.enabled:
      self.lists[name][self.frame].append(arr)

  def stacked(self):
    out = {}
    for name, per_frame in self.data.items():
      frames = sorted(per_frame)
      out[name] = mx.stack([per_frame[f] for f in frames])
    for name, per_frame in self.lists.items():
      frames = sorted(per_frame)
      out[name] = mx.stack([mx.stack(per_frame[f]) for f in frames])
    return out


def hook(rec, obj, name, record_input=False, values_only=True):
  """Wraps obj.step / obj.step_with_emits to record the output sequence."""
  for method in ('step', 'step_with_emits'):
    if not hasattr(obj, method):
      continue
    orig = getattr(obj, method)

    def wrapped(x, state, *args, _orig=orig, **kw):
      out = _orig(x, state, *args, **kw)
      y = out[0]
      rec.put(name, y.values if values_only else y.values)
      if not values_only:
        rec.put(name + '.mask', y.mask)
      if record_input:
        rec.put(name + '.input', x.values)
      return out

    object.__setattr__(obj, method, wrapped)


def instrument_lm(rec, sampler):
  from magenta_rt.mlx import depthformer as dfm
  df = sampler.depthformer
  hook(rec, df.encoder.body, 'encoder.out', record_input=True)
  hook(rec, df.decoder.temporal_body, 'temporal.out', record_input=True)
  blocks = df.decoder.temporal_body.layers[0].layers
  for i, blk in enumerate(blocks):
    hook(rec, blk, f'temporal.layers.{i}.out')
  hook(rec, blocks[0].layers[0], 'temporal.layers.0.self_attn_residual_out')
  hook(rec, blocks[0].layers[1], 'temporal.layers.0.cross_attn_residual_out')
  hook(rec, blocks[0].layers[2], 'temporal.layers.0.ffn_residual_out')

  orig_sample = dfm._sample_categorical_with_temperature
  orig_hidden = dfm._step_all_but_last

  @functools.wraps(orig_sample)
  def sample(logits, *a, **kw):
    rec.append('depth.logits_window', logits.values[0, 0])
    s = orig_sample(logits, *a, **kw)
    return s

  def hidden(serial, x, state, *, training):
    rec.append('depth.input', x.values[0, 0])
    h, st = orig_hidden(serial, x, state, training=training)
    rec.append('depth.hidden', h.values[0, 0])
    return h, st

  dfm._sample_categorical_with_temperature = sample
  dfm._step_all_but_last = hidden
  hook(rec, sampler.layers[0], 'tokens.unique')
  hook(rec, sampler.layers[1], 'tokens.codes')


def instrument_codec(rec, sampler):
  hook(rec, sampler.layers[2], 'codec.rvq_embedding')
  d = sampler.spectrostream.decoder.layers
  hook(rec, d[1], 'codec.input.out')
  hook(rec, d[2], 'codec.reshape.out')
  hook(rec, d[3], 'codec.input_unit.out')
  hook(rec, d[4], 'codec.decoder_0.out')
  child = d[5].child_layer.layers
  for i in range(6):
    hook(rec, child[i], f'codec.decoder_{i + 1}.out_batched')
  hook(rec, child[6], 'codec.output.out_batched')
  hook(rec, d[5], 'codec.grouped.out')
  hook(rec, d[6], 'codec.lookahead.out', values_only=False)
  hook(rec, sampler.spectrostream.inverse_stft, 'codec.istft.out')
  hook(rec, sampler.layers[4], 'codec.int16.out')


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def python_run(sampler, exp, block, frames, temperature, top_k, forced=None,
               rec=None, capture_frames=0):
  """Steps the whole MagentaRTSampler like export.streaming_step does."""
  ispec = C.input_spec(exp)
  constants = {'temperature': mx.array([temperature], mx.float32),
               'top_k': mx.array([top_k], mx.int32)}
  state = sampler.get_initial_state(1, ispec, constants=constants, training=False)
  x = C.sl.Sequence(mx.array(block.reshape(1, 1, -1), mx.int32),
                    mx.ones((1, 1), mx.bool_))
  audio, codes = [], []
  for f in range(frames):
    if rec is not None:
      rec.frame = f
      rec.enabled = f < capture_frames
    ft = forced[f] if forced is not None else np.full((12,), -1, np.int32)
    dyn = dict(constants)
    dyn['forced_output'] = mx.array(ft.reshape(1, 12), mx.int32)
    y, state, _ = sampler.step_with_emits(x=x, state=state, constants=dyn, training=False)
    # state[0] = sampler state; previous_output holds the unique codes.
    uniq = state[0][1].values
    mx.eval(y.values, uniq)
    audio.append(np.array(y.values[0]))
    codes.append(np.array(uniq[0, 0]))
  if rec is not None:
    rec.enabled = False
  return np.stack(audio), np.stack(codes)  # [F,1920,2] int16, [F,12] unique ids


def codec_run(sampler, codes, rec, capture_frames):
  """Codec only: codes [F,12] (0..1023) -> RVQ embed -> decoder -> iSTFT -> int16."""
  layers = sampler.layers[2:]
  spec = C.sl.ChannelSpec((12,), mx.int32)
  states = []
  for l in layers:
    states.append(l.get_initial_state(1, spec, training=False))
    spec = l.get_output_spec(spec)
  outs_f, outs_i = [], []
  for f in range(codes.shape[0]):
    rec.frame = f
    rec.enabled = True  # rvq/istft/int16 for all frames; trimmed below
    x = C.sl.Sequence(mx.array(codes[f].reshape(1, 1, 12), mx.int32), mx.ones((1, 1), mx.bool_))
    for i, l in enumerate(layers):
      x, states[i] = l.step(x, states[i], training=False)
      if i == 1:
        outs_f.append(x.values[0])
    mx.eval(x.values)
    outs_i.append(x.values[0])
  rec.enabled = False
  data = rec.stacked()
  keep_all = {'codec.rvq_embedding', 'codec.istft.out', 'codec.int16.out'}
  out = {}
  for k, v in data.items():
    out[k] = v if k in keep_all else v[:capture_frames]
  out['codec.audio_f32'] = mx.stack(outs_f)
  out['codec.audio_int16'] = mx.stack(outs_i)
  return out


def mlxfn_run(fn, init_state, exp, block, frames, temperature, top_k, forced=None):
  cond = mx.array(block[:-3].reshape(1, 1, -1), mx.int32)
  args = [cond, mx.array([temperature], mx.float32), mx.array([top_k], mx.int32)]
  args += [mx.array([s], mx.float32) for s in CFG_SCALES]
  state = list(init_state)
  audio = []
  for f in range(frames):
    ft = forced[f] if forced is not None else np.full((12,), -1, np.int32)
    outs = fn(args + [mx.array(ft.reshape(1, 12), mx.int32)] + state)
    mx.eval(outs)
    audio.append(np.array(outs[0][0]).T)  # [1,2,1920] -> [1920,2]
    state = list(outs[1:])
  return np.stack(audio)


def save(path, tensors, meta):
  tensors = {k: mx.contiguous(v) for k, v in tensors.items()}
  mx.save_safetensors(str(path), tensors, metadata={k: str(v) for k, v in meta.items()})
  print(f'wrote {path}: {len(tensors)} tensors')
  for k in sorted(tensors):
    print(f'    {k:55s} {tuple(tensors[k].shape)} {tensors[k].dtype}')


def diff_stats(a, b):
  a = a.astype(np.float64)
  b = b.astype(np.float64)
  d = np.abs(a - b)
  return {'max_abs': float(d.max()), 'mean_abs': float(d.mean()),
          'num_differing': int((d > 0).sum()), 'num': int(d.size)}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--frames-codec', type=int, default=50)
  ap.add_argument('--frames-lm', type=int, default=20)
  ap.add_argument('--capture-frames', type=int, default=3)
  ap.add_argument('--codec-capture-frames', type=int, default=6)
  ap.add_argument('--skip-bf16', action='store_true')
  ap.add_argument('--skip-mlxfn', action='store_true')
  ap.add_argument('--lm-frames', type=int, default=0,
                  help='Also write lm_greedy_long_q8.safetensors: tokens and audio of a '
                       'greedy 8-bit run this many frames long (no captures), checked '
                       'against the .mlxfn unless --skip-mlxfn. 0 skips it.')
  ap.add_argument('--only-long', action='store_true',
                  help='Write only lm_greedy_long_q8.safetensors (needs --lm-frames).')
  ap.add_argument('--source-semantics', action='store_true',
                  help='Use magenta_rt v3.0.0 source semantics (CFG token offset 6, '
                       'bf16 encoder branch mean) instead of reproducing the shipped .mlxfn.')
  args = ap.parse_args()
  compat = not args.source_semantics
  out_dir = C.REFERENCE_DIR if compat else C.REFERENCE_DIR.parent / 'reference_source_semantics'
  out_dir.mkdir(parents=True, exist_ok=True)
  parity = {'mlxfn_compat': compat}
  if compat:
    C.apply_mlxfn_compat()

  sampler, exp = C.build_sampler(quantize_bits=8)
  block = C.conditioning_block(exp, MUSICCOCA_TOKENS, CFG_SCALES, mlxfn_compat=compat)
  mlxfn_block = C.conditioning_block(exp, MUSICCOCA_TOKENS, CFG_SCALES, mlxfn_compat=False)
  print('conditioning block (144 ids):', block.tolist())
  base_meta = {
      'musiccoca_tokens_raw': MUSICCOCA_TOKENS,
      'cfg_scales_musiccoca_notes_drums': list(CFG_SCALES),
      'conditioning_ids': block.tolist(),
      'mlxfn_compat': compat,
  }

  # 0. Long greedy run (8-bit), past the temporal KV window (42 frames) wrapping.
  if args.lm_frames > 0:
    print(f'long greedy run, {args.lm_frames} frames ...')
    l_audio, l_uniq = python_run(sampler, exp, block, args.lm_frames, 0.0, 1)
    long_meta = dict(base_meta, temperature=0.0, top_k=1, quantization='q8_affine_g64',
                     frames=args.lm_frames)
    if not args.skip_mlxfn:
      fn = mx.import_function(str(C.MLXFN))
      st = mx.load(str(C.MLXFN_STATE))
      init_state = [st[f'state_{i}'] for i in range(len(st))]
      m = mlxfn_run(fn, init_state, exp, mlxfn_block, args.lm_frames, 0.0, 1)
      long_meta['audio_int16_python_q8_vs_mlxfn'] = json.dumps(diff_stats(l_audio, m))
      print('  python vs .mlxfn:', long_meta['audio_int16_python_q8_vs_mlxfn'])
      del fn, st, init_state
    save(out_dir / 'lm_greedy_long_q8.safetensors',
         {'tokens.unique_all': mx.array(l_uniq.astype(np.int32)),
          'tokens.codes_all': mx.array(((l_uniq - 6) % 1024).astype(np.int32)),
          'audio_int16': mx.array(l_audio),
          'conditioning_ids': mx.array(block)},
         long_meta)
  if args.only_long:
    return

  # 1. Sampled run (deterministic: rng key 42) -> codec tokens with real audio.
  print('sampled run ...')
  s_audio, s_uniq = python_run(sampler, exp, block, args.frames_codec,
                               SAMPLED_TEMPERATURE, SAMPLED_TOP_K)
  s_codes = ((s_uniq - 6) % 1024).astype(np.int32)
  print('  sampled audio rms (int16 units):', float(np.sqrt((s_audio.astype(np.float64) ** 2).mean())))

  # 2. Codec reference from those tokens (fresh codec state).
  rec = Recorder()
  instrument_codec(rec, sampler)
  codec = codec_run(sampler, s_codes, rec, args.codec_capture_frames)
  codec['codec.codes'] = mx.array(s_codes)
  codec_vs_full = diff_stats(np.array(codec['codec.audio_int16']), s_audio)
  parity['codec_standalone_vs_full_sampler_audio_int16'] = codec_vs_full
  save(out_dir / 'codec_reference.safetensors', codec,
       dict(base_meta, source='sampled run T=1.3 top_k=40, rng key 42, 8-bit LM',
            capture_frames=args.codec_capture_frames))

  # 3. Greedy LM reference (8-bit, as shipped).
  rec = Recorder()
  instrument_lm(rec, sampler)
  g_audio, g_uniq = python_run(sampler, exp, block, args.frames_lm, 0.0, 1,
                               rec=rec, capture_frames=args.frames_lm)
  lm = rec.stacked()
  # Only keep per-layer temporal detail for the first capture_frames frames.
  for k in list(lm):
    if k.startswith('temporal.layers.'):
      lm[k] = lm[k][:args.capture_frames]
  lm['tokens.unique_all'] = mx.array(g_uniq.astype(np.int32))
  lm['tokens.codes_all'] = mx.array(((g_uniq - 6) % 1024).astype(np.int32))
  lm['audio_int16'] = mx.array(g_audio)
  lm['conditioning_ids'] = mx.array(block)
  save(out_dir / 'lm_greedy_q8.safetensors', lm,
       dict(base_meta, temperature=0.0, top_k=1, quantization='q8_affine_g64'))

  # 4. Python vs .mlxfn parity.
  if not args.skip_mlxfn:
    fn = mx.import_function(str(C.MLXFN))
    st = mx.load(str(C.MLXFN_STATE))
    init_state = [st[f'state_{i}'] for i in range(len(st))]
    n = args.frames_lm
    m = mlxfn_run(fn, init_state, exp, mlxfn_block, n, 0.0, 1)
    parity['greedy_audio_int16_python_q8_vs_mlxfn'] = diff_stats(g_audio[:n], m)
    m = mlxfn_run(fn, init_state, exp, mlxfn_block, args.frames_codec,
                  SAMPLED_TEMPERATURE, SAMPLED_TOP_K)
    parity['sampled_audio_int16_python_q8_vs_mlxfn'] = diff_stats(s_audio, m)
    # First differing frame, if any.
    d = np.abs(s_audio.astype(np.int64) - m.astype(np.int64)).reshape(len(m), -1).max(1)
    parity['sampled_first_differing_frame'] = int(np.argmax(d > 0)) if (d > 0).any() else None
    # Forced tokens are *unique* ids (6 + level*1024 + code), the decoder's id space.
    s_forced = (s_codes + 6 + 1024 * np.arange(12)).astype(np.int32)
    m = mlxfn_run(fn, init_state, exp, mlxfn_block, args.frames_codec, SAMPLED_TEMPERATURE,
                  SAMPLED_TOP_K, forced=s_forced)
    parity['forced_codes_audio_int16_codec_reference_vs_mlxfn'] = diff_stats(
        np.array(codec['codec.audio_int16']), m)
    if compat:
      # For information: the unpatched v3.0.0 Python source vs the shipped graph.
      C.remove_mlxfn_compat()
      src_block = C.conditioning_block(exp, MUSICCOCA_TOKENS, CFG_SCALES, mlxfn_compat=False)
      a, _ = python_run(sampler, exp, src_block, n, 0.0, 1)
      m = mlxfn_run(fn, init_state, exp, mlxfn_block, n, 0.0, 1)
      parity['greedy_audio_int16_unpatched_source_vs_mlxfn'] = diff_stats(a, m)
      C.apply_mlxfn_compat()
    print(json.dumps(parity, indent=1))

  # 5. Greedy LM reference with the unquantized bf16 LM.
  if not args.skip_bf16:
    del sampler
    mx.clear_cache()
    sampler_bf16, _ = C.build_sampler(quantize_bits=None)
    rec = Recorder()
    instrument_lm(rec, sampler_bf16)
    b_audio, b_uniq = python_run(sampler_bf16, exp, block, args.frames_lm, 0.0, 1,
                                 rec=rec, capture_frames=args.frames_lm)
    lmb = rec.stacked()
    for k in list(lmb):
      if k.startswith('temporal.layers.'):
        lmb[k] = lmb[k][:args.capture_frames]
    lmb['tokens.unique_all'] = mx.array(b_uniq.astype(np.int32))
    lmb['tokens.codes_all'] = mx.array(((b_uniq - 6) % 1024).astype(np.int32))
    lmb['audio_int16'] = mx.array(b_audio)
    lmb['conditioning_ids'] = mx.array(block)
    save(out_dir / 'lm_greedy_bf16.safetensors', lmb,
         dict(base_meta, temperature=0.0, top_k=1, quantization='none (bf16)'))
    parity['greedy_tokens_bf16_vs_q8_equal_fraction'] = float((b_uniq == g_uniq).mean())

  parity['greedy_tokens_q8_first_frames'] = ((g_uniq[:5] - 6) % 1024).tolist()
  (out_dir / 'parity.json').write_text(json.dumps(parity, indent=1))
  print(json.dumps(parity, indent=1))


if __name__ == '__main__':
  main()
