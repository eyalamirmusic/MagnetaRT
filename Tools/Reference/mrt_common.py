"""Shared helpers: build the Python MLX MagentaRTSampler for mrt2_small and load weights.

Mirrors magenta_rt/mlx/export.py::main() (model construction, load_weights,
optional 8-bit quantization, make_arrays_contiguous) so that the in-process
Python model is the same computation the shipped mrt2_small.mlxfn was traced
from.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MAGENTA_SRC = REPO_ROOT / 'build' / '_deps' / 'magenta-realtime-src'
if str(MAGENTA_SRC) not in sys.path:
  sys.path.insert(0, str(MAGENTA_SRC))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
import sequence_layers.mlx as sl  # noqa: E402

MAGENTA_HOME = Path(
    os.environ.get('MAGENTA_HOME', str(Path.home() / 'Documents' / 'Magenta'))
)
V3 = MAGENTA_HOME / 'magenta-rt-v3'
CHECKPOINT = V3 / 'checkpoints' / 'mrt2_small.safetensors'
MLXFN = V3 / 'models' / 'mrt2_small' / 'mrt2_small.mlxfn'
MLXFN_STATE = V3 / 'models' / 'mrt2_small' / 'mrt2_small_state.safetensors'
EDSL_DIR = V3 / 'edsl'
REFERENCE_DIR = EDSL_DIR / 'reference'

MODEL_NAME = 'mrt2_small'
# The exported mlxfn feeds conditioning tokens as raw + NUM_RESERVED_TOKENS + 1.
TOKEN_OFFSET = 7


def build_sampler(quantize_bits: int | None = 8, group_size: int = 64,
                  checkpoint: Path = CHECKPOINT, contiguous: bool = True):
  """Builds MagentaRTSampler exactly as export.py does (num_cfgs=0)."""
  from magenta_rt.mlx import model as model_lib
  from magenta_rt.mlx import spectrostream, system
  from magenta_rt.mlx.export import make_arrays_contiguous
  from magenta_rt.mlx.load_weights import load_weights
  from magenta_rt.mlx.quantize import quantize_model

  exp = model_lib.get_model_class(MODEL_NAME)()
  df_cfg = exp.depthformer_config(num_active_codebooks=None)
  ss_cfg = spectrostream.stft_spectrostream_40ms_generic_48khz_stereo_config(
      rvq_truncation_level=exp.spectrostream.rvq_truncation_level,
      use_unique_codes=False,
  )
  sampler = system.MagentaRTSampler.Config(
      depthformer=df_cfg, spectrostream=ss_cfg, int16_outputs=False
  ).make()
  load_weights(sampler, str(checkpoint), num_input_channels=exp.input_num_channels)
  if quantize_bits and quantize_bits < 32:
    quantize_model(sampler, group_size=group_size, bits=quantize_bits)
  if contiguous:
    make_arrays_contiguous(sampler)
  return sampler, exp


def input_spec(exp):
  return sl.ChannelSpec(shape=(exp.input_num_channels,), dtype=mx.int32)


def cfg_scale_tokens(exp, scales):
  """Raw float CFG scales -> token ids exactly like export._discretize_cfg_token.

  `scales` is the list of float scales in input_configs order of the
  cfg_scale_keys (musiccoca, notes, drums). Returns int32 token ids (already
  including each config's token_offset).
  """
  from magenta_rt.mlx.export import _discretize_cfg_token
  cfgs = []
  for c in exp.input_configs:
    if c.cfg_scale_keys:
      for _ in c.cfg_scale_keys:
        cfgs.append(c)
  toks = [
      _discretize_cfg_token(mx.array([s], mx.float32), c.step,
                            c.codebook_size - 1, c.token_offset, c.cfg_min)
      for s, c in zip(scales, cfgs)
  ]
  return mx.concatenate(toks).astype(mx.int32)


def conditioning_block(exp, musiccoca_tokens, cfg_scales=(3.0, 1.0, 1.0),
                       mlxfn_compat=True):
  """Builds the 144 int32 encoder input ids for one frame.

  musiccoca_tokens: 12 raw MusicCoCa RVQ codes (0..1023) or -1 for masked.
  Notes (128) and drums (1) are fully masked (-1). All non-CFG tokens get
  +TOKEN_OFFSET (=7). CFG tokens are binned like export._discretize_cfg_token
  with offset cfg.token_offset (=6, as magenta_rt v3.0.0 source and the JAX
  system do). The *shipped* mrt2_small.mlxfn was exported from older code that
  added 7 to the CFG bins instead; mlxfn_compat=True reproduces that (+1).
  """
  cond = []
  for c in exp.input_configs:
    if c.cfg_scale_keys:
      continue
    if c.key == 'mulan_tokens_25hz':
      cond.extend(list(musiccoca_tokens))
    else:
      cond.extend([-1] * c.rvq_truncation_level)
  cond = np.array(cond, np.int32) + TOKEN_OFFSET
  cfg = np.array(cfg_scale_tokens(exp, cfg_scales)) + (1 if mlxfn_compat else 0)
  full = np.concatenate([cond, cfg]).astype(np.int32)
  return full


_COMPAT_APPLIED = [False]
_ORIG_MEAN = []


def remove_mlxfn_compat():
  if _COMPAT_APPLIED[0]:
    from sequence_layers.mlx._src import utils as slu
    slu.sequence_broadcast_mean = _ORIG_MEAN[0]
    _COMPAT_APPLIED[0] = False


def apply_mlxfn_compat():
  """Patches the one numeric difference between v3.0.0 source and the shipped graph.

  The shipped mrt2_small.mlxfn averages the two encoder branches (MusicCoCa
  projection and regular-token mean) in float32: bf16((f32(a) + f32(b)) / 2).
  sequence-layers 0.3 does it in bf16: (a + b) / 2. With this patch (plus the
  +1 CFG token offset in conditioning_block) the Python model reproduces the
  .mlxfn bit-exactly (audio, greedy and sampled).
  """
  if _COMPAT_APPLIED[0]:
    return
  from sequence_layers.mlx._src import utils as slu
  if not _ORIG_MEAN:
    _ORIG_MEAN.append(slu.sequence_broadcast_mean)

  def mean_f32(*seqs):
    dt = seqs[0].dtype
    s = slu.sequence_broadcast_add(
        *[x.apply_values_masked(lambda v: v.astype(mx.float32)) for x in seqs])
    return s.apply_values_masked(lambda v: (v / len(seqs)).astype(dt))

  slu.sequence_broadcast_mean = mean_f32
  _COMPAT_APPLIED[0] = True


def flatten_state(state):
  from magenta_rt.mlx.export import _flatten_state
  return _flatten_state(state)


def unflatten_state(flat, structure):
  from magenta_rt.mlx.export import _unflatten_state
  return _unflatten_state(flat, structure)


def named_arrays(module, prefix=''):
  """Yields (dotted_path, array) for every mx.array held by `module`.

  Includes underscore attributes and lists (what mx.export captures).
  """
  import mlx.nn as nn
  out = {}
  seen = set()

  def rec(obj, path):
    if isinstance(obj, mx.array):
      out[path] = obj
    elif isinstance(obj, nn.Module):
      if id(obj) in seen:
        return
      seen.add(id(obj))
      for k, v in obj.items():
        rec(v, f'{path}.{k}' if path else k)
    elif isinstance(obj, dict):
      for k, v in obj.items():
        rec(v, f'{path}.{k}' if path else str(k))
    elif isinstance(obj, (list, tuple)):
      for i, v in enumerate(obj):
        rec(v, f'{path}.{i}' if path else str(i))

  rec(module, prefix)
  return out
