"""Reference data for the C++ EDSL port of the SpectroStream encoder.

The encoder turns 48 kHz stereo into the codec's RVQ codes; magentart's audio
prefill (MLXEngine::prefill_state) runs it as the layer-mode graph
spectrostream_encoder.mlxfn over a fixed 28 s input and teacher-forces the
codes into the LM.

This script:
  1. makes a test clip: a sampled run of the Python mrt2_small model (8-bit,
     T=1.3, top_k=40), played level (int16 / 32768);
  2. encodes it three ways and cross-checks them:
       - `spec`: the encoder written out in plain MLX ops, in the layouts and
         with the padding the C++ port uses (it documents the port);
       - `layer`: sequence_layers' own waveform_to_codes_layer.layer();
       - `mlxfn`: the shipped spectrostream_encoder.mlxfn, on the clip padded
         to 28 s exactly as prefill_state pads it;
  3. writes edsl/reference/encoder_reference.safetensors with the clip, the
     spec's per-stage outputs for the first frames, the embeddings and codes.

Usage:
  .venv/bin/python make_encoder_reference.py [--frames 300] [--tap-frames 64]
"""

import argparse
import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import export_weights as E
import mrt_common as C

FRAME_SAMPLES = 1920
HOP = 480
FFT = 960
BINS = 480
ENCODER_INPUT_SAMPLES = 1344000  # MLXEngine::prefill_state's kEncoderInputSamples
RATIOS = [(1, 2), (1, 2), (1, 3), (1, 2), (1, 2), (2, 2), (2, 1)]
LEVELS = 12


# ---------------------------------------------------------------------------
# The encoder in plain ops (what the C++ port computes)
# ---------------------------------------------------------------------------

def hann_periodic(n):
  return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def spec_stft(audio):
  """[S, 2] -> [2 groups, S/480, 480, 2 (re, im)].

  reverse_causal framing: frame t is samples [480 t, 480 t + 960), zeros past
  the end. Hann (periodic) window, rfft 960, the Nyquist bin dropped
  (keep_dc=True). Group g is audio channel g's real and imaginary parts, the
  channel pairs BatchedParallelChannels splits the [re0, im0, re1, im1] view
  into.
  """
  s = audio.shape[0]
  t = s // HOP
  padded = mx.concatenate([audio, mx.zeros((HOP, 2), audio.dtype)])
  idx = mx.arange(t)[:, None] * HOP + mx.arange(FFT)[None, :]
  frames = padded[idx] * mx.array(hann_periodic(FFT))[None, :, None]  # [T, 960, 2]
  spectrum = mx.fft.rfft(frames, n=FFT, axis=1)[:, :BINS]  # [T, 480, 2]
  out = mx.stack([mx.real(spectrum), mx.imag(spectrum)], axis=-1)  # [T, 480, 2, 2]
  return out.transpose(2, 0, 1, 3)


def elu(x):
  return nn.elu(x)


def conv(x, w, b, stride=(1, 1)):
  """modeling.py conv2d: semicausal in time, SpectroStream's own frequency pad."""
  _, kt, kf, _ = w.shape
  st, sf = stride
  front = max(kt - st, 0)
  back = st - 1 if kt >= st else kt - 1
  pf = max(kf - sf, 0)
  x = mx.pad(x, [(0, 0), (front, back), (pf // 2, pf - pf // 2), (0, 0)])
  return mx.conv2d(x, w, stride=stride) + b


def avgpool(x, pt, pf):
  n, t, f, c = x.shape
  x = x[:, :t // pt * pt, :f // pf * pf]
  return x.reshape(n, t // pt, pt, f // pf, pf, c).mean(axis=(2, 4))


def unit(x, w, name, stride):
  h = conv(elu(x), *w[f'{name}.conv'])
  y = conv(elu(h), *w[f'{name}.conv_a'], stride=stride)
  s = x
  if stride != (1, 1):
    s = avgpool(s, *stride)
  if f'{name}.shortcut' in w:
    s = conv(s, *w[f'{name}.shortcut'])
  return y + s


def spec_encode(audio, w, taps=None):
  """[S, 2] -> embeddings [S/1920, 256]; taps get every stage's output."""
  def tap(name, v):
    if taps is not None:
      mx.eval(v)
      taps[name] = v
    return v

  x = tap('stft', spec_stft(audio))
  x = tap('base_conv', conv(x, *w['base_conv']))
  for k in range(6):
    x = tap(f'encoder_{k}', unit(x, w, f'encoder_{k}', RATIOS[k]))
  g, t, f, c = x.shape  # concat the groups' channels: [1, T, F, 2C]
  x = x.transpose(1, 2, 0, 3).reshape(1, t, f, g * c)
  x = tap('encoder_6', unit(x, w, 'encoder_6', RATIOS[6]))
  x = tap('bottleneck', unit(x, w, 'bottleneck', (1, 1)))
  t = x.shape[1]
  x = x.reshape(1, t, 1, -1)  # Flatten: frequency-major, 5 x 256
  last = conv(x, *w['output.conv1x1_last'])
  b1 = conv(elu(x), *w['output.conv1x1_b1'])
  x = last + conv(elu(b1), *w['output.conv1x1_b2'])
  return tap('embedding', x.reshape(t, -1))


def spec_codes(embeddings, codebooks, levels=LEVELS):
  """ResidualVectorQuantizer.embeddings_to_codes, the same expression."""
  residual = embeddings
  codes = []
  for i in range(levels):
    e = codebooks[i]
    d = (mx.sum(residual ** 2, axis=-1, keepdims=True) - 2 * residual @ e.T
         + mx.sum(e ** 2, axis=-1))
    code = mx.argmin(d, axis=-1)
    residual = residual - mx.take(e, code, axis=0)
    codes.append(code)
  return mx.stack(codes, axis=-1).astype(mx.int32)


# ---------------------------------------------------------------------------


def test_clip(frames):
  from make_reference import CFG_SCALES, MUSICCOCA_TOKENS, SAMPLED_TEMPERATURE, SAMPLED_TOP_K
  from make_reference import python_run
  C.apply_mlxfn_compat()
  sampler, exp = C.build_sampler(quantize_bits=8)
  block = C.conditioning_block(exp, MUSICCOCA_TOKENS, CFG_SCALES, mlxfn_compat=True)
  audio, _ = python_run(sampler, exp, block, frames, SAMPLED_TEMPERATURE, SAMPLED_TOP_K)
  del sampler
  mx.clear_cache()
  return (audio.reshape(-1, 2).astype(np.float32) / 32768.0).astype(np.float32)


def stats(a, b):
  a = np.asarray(a, np.float64)
  b = np.asarray(b, np.float64)
  d = np.abs(a - b)
  return {'max_abs': float(d.max()), 'mean_abs': float(d.mean()),
          'max_ref': float(np.abs(b).max())}


def code_match(a, b):
  a = np.asarray(a)
  b = np.asarray(b)
  return {'frames_identical': int((a == b).all(axis=1).sum()), 'frames': int(a.shape[0]),
          'codes_identical': int((a == b).sum()), 'codes': int(a.size),
          'first_level_differing': [int(np.argmax(r)) for r in (a != b) if r.any()][:20]}


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--frames', type=int, default=300, help='test clip length in 40 ms frames')
  ap.add_argument('--tap-frames', type=int, default=64,
                  help='STFT frames of every stage written (a multiple of 4)')
  ap.add_argument('--skip-mlxfn', action='store_true')
  args = ap.parse_args()
  assert args.tap_frames % 4 == 0
  out_dir = C.REFERENCE_DIR
  out_dir.mkdir(parents=True, exist_ok=True)

  print(f'test clip: {args.frames} frames ...')
  audio_np = test_clip(args.frames)
  print('  rms', float(np.sqrt((audio_np.astype(np.float64) ** 2).mean())),
        'peak', float(np.abs(audio_np).max()))
  audio = mx.array(audio_np)

  ss = C.build_spectrostream()
  w = {name: (conv.kernel, conv.bias) for name, conv in E.encoder_modules(ss).items()}
  codebooks = ss.quantizer.embedding

  taps = {}
  emb = spec_encode(audio, w, taps)
  codes = spec_codes(emb, codebooks)
  mx.eval(emb, codes)
  report = {}

  # sequence_layers' layer(), on the clip and on the 28 s buffer.
  def layer_embeddings(x):
    seq = C.sl.Sequence(x[None], mx.ones((1, x.shape[0]), mx.bool_))
    y = ss.waveform_to_embeddings_layer.layer(seq, training=False)
    mx.eval(y.values)
    return y.values[0]

  layer_emb = layer_embeddings(audio)
  layer_codes = spec_codes(layer_emb, codebooks)
  report['embedding_spec_vs_layer'] = stats(emb, layer_emb)
  report['codes_spec_vs_layer'] = code_match(codes, layer_codes)

  padded = mx.concatenate([audio, mx.zeros((ENCODER_INPUT_SAMPLES - audio.shape[0], 2))])
  long_emb = layer_embeddings(padded)[:args.frames]
  report['embedding_spec_vs_layer_28s'] = stats(emb, long_emb)
  report['codes_spec_vs_layer_28s'] = code_match(codes, spec_codes(long_emb, codebooks))

  # Per-stage, spec vs layer, for the record: the stft (the first layer).
  stft_layer = ss.stft.layer(C.sl.Sequence(audio[None], mx.ones((1, audio.shape[0]), mx.bool_)),
                             training=False).values[0]  # [T, 480, 4]
  report['stft_spec_vs_layer'] = stats(taps['stft'].transpose(1, 2, 0, 3).reshape(stft_layer.shape),
                                       stft_layer)

  tensors = {
      'audio': audio,
      'embedding': emb,
      'codes': codes,
  }

  if not args.skip_mlxfn:
    fn = mx.import_function(str(C.ENCODER_MLXFN))
    out = fn([padded[None]])[0]
    mx.eval(out)
    print('  mlxfn output', out.shape, out.dtype)
    mlxfn_codes = np.array(out[0, :args.frames, :LEVELS]).astype(np.int32)
    report['codes_spec_vs_mlxfn'] = code_match(codes, mlxfn_codes)
    report['codes_layer_28s_vs_mlxfn'] = code_match(
        spec_codes(long_emb, codebooks), mlxfn_codes)
    tensors['codes_mlxfn'] = mx.array(mlxfn_codes)
    silent = fn([mx.zeros((1, ENCODER_INPUT_SAMPLES, 2))])[0]
    total = silent.shape[1]
    middle = max(25, total // 2)
    report['silent_codes_mlxfn_middle'] = np.array(silent[0, middle, :LEVELS]).tolist()
    report['silent_codes_mlxfn_all_equal_from'] = int(
        np.argmax((np.array(silent[0, :, :LEVELS]) == np.array(silent[0, middle, :LEVELS])).all(1)))
    report['codes_mlxfn_levels'] = int(out.shape[2])
    del fn

  silent_emb = spec_encode(mx.zeros((FRAME_SAMPLES * 16, 2)), w)
  report['silent_codes_spec'] = np.array(spec_codes(silent_emb, codebooks)[8]).tolist()

  n = args.tap_frames
  for name, v in taps.items():
    if name == 'embedding':
      continue
    rate = {'encoder_5': 2, 'encoder_6': 4, 'bottleneck': 4}.get(name, 1)
    tensors[f'tap.{name}'] = v[:, :n // rate]

  meta = {
      'frames': args.frames,
      'tap_frames': n,
      'clip': 'python mrt2_small q8, T=1.3 top_k=40 (make_reference sampled run), int16/32768',
      'layouts': json.dumps({
          'audio': '[samples, 2]',
          'tap.stft': '[2 groups, T, 480, 2 (re, im)]',
          'tap.base_conv .. tap.encoder_5': '[2 groups, T_k, F_k, C_k]',
          'tap.encoder_6, tap.bottleneck': '[1, T/4, 5, 256]',
          'embedding': '[frames, 256]',
          'codes': '[frames, 12]',
      }),
      'report': json.dumps(report),
  }
  path = out_dir / 'encoder_reference.safetensors'
  mx.save_safetensors(str(path), {k: mx.contiguous(v) for k, v in tensors.items()},
                      metadata={k: str(v) for k, v in meta.items()})
  print(f'wrote {path}')
  for k in sorted(tensors):
    print(f'    {k:30s} {tuple(tensors[k].shape)} {tensors[k].dtype}')
  print(json.dumps(report, indent=1))


if __name__ == '__main__':
  main()
