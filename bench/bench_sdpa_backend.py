"""SDPA backend probe and A/B for the ``sdpa_backend`` flag.

Run on the GPU machine (RTX PRO 6000, sm_120): loads the model once, then

1. probes which ``torch.nn.attention.SDPBackend`` values can actually run at the
   real attention shape (B=1, heads=18, head_dim=256, L~4196, bf16), with and
   without the block-diagonal bool mask;
2. profiles one SDPA call under the default dispatch to record which kernel
   PyTorch picks today, with and without the mask;
3. times one attention layer per available backend (with and without mask);
4. A/B-generates 1024x1024, 12 steps, seed 0, fox prompt, using the default
   dispatch with the mask kept (mem-efficient, the only backend that runs
   with the block mask) as the reference. Each configuration runs in
   try/except: forced sdpa_backend values that cannot take the mask are
   recorded as "unavailable: <error>" and never abort the run; survivors
   report max pixel diff and pixels-changed percent vs the reference.

Usage: python -u bench/bench_sdpa_backend.py
"""

import json
import statistics
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

SIZE = 1024
NUM_STEPS = 12
PROMPT = "a red fox standing in fresh snow at dawn, photograph"
# cond_len (100-token prompt) + 4096 image tokens, per docs/architecture.md.
SEQ_LEN = 4196
NUM_HEADS = 18
HEAD_DIM = 256
BACKENDS = {
  "flash": SDPBackend.FLASH_ATTENTION,
  "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
  "cudnn": SDPBackend.CUDNN_ATTENTION,
  "math": SDPBackend.MATH,
}


def make_qkv(device, dtype, seq_len=SEQ_LEN, with_mask=False):
  gen = torch.Generator(device="cpu").manual_seed(0)
  q = torch.randn(1, NUM_HEADS, seq_len, HEAD_DIM, generator=gen).to(device, dtype)
  k = torch.randn(1, NUM_HEADS, seq_len, HEAD_DIM, generator=gen).to(device, dtype)
  v = torch.randn(1, NUM_HEADS, seq_len, HEAD_DIM, generator=gen).to(device, dtype)
  mask = None
  if with_mask:
    seg = torch.ones(1, seq_len, dtype=torch.long, device=device)
    mask = (seg.unsqueeze(2) == seg.unsqueeze(1)).unsqueeze(1)
  return q, k, v, mask


def probe_availability(device, dtype):
  """Which backends run at head_dim=256, with and without the block mask."""
  report = {}
  for with_mask in (False, True):
    q, k, v, mask = make_qkv(device, dtype, with_mask=with_mask)
    report[f"mask={with_mask}"] = {}
    for name, backend in BACKENDS.items():
      try:
        with sdpa_kernel([backend]):
          out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        torch.cuda.synchronize()
        report[f"mask={with_mask}"][name] = f"ok (out {tuple(out.shape)})"
      except Exception as e:
        report[f"mask={with_mask}"][name] = f"unavailable: {type(e).__name__}: {e}"
  return report


def _event_time_total(ev):
  """Total time of a profiler FunctionEventAvg across torch builds.

  Newer builds renamed cuda_time_total -> device_time_total; some builds only
  keep the self_* variants. Returns (microseconds, field_name).
  """
  for field in ("device_time_total", "self_device_time_total", "self_cpu_time_total"):
    if hasattr(ev, field):
      return getattr(ev, field), field
  raise AttributeError(
    f"no known time field on {type(ev).__name__}: "
    f"{[a for a in dir(ev) if 'time' in a.lower()]}"
  )


def default_dispatched_kernel(device, dtype):
  """Kernel names PyTorch dispatches today (no sdpa_kernel restriction)."""
  from torch.profiler import ProfilerActivity, profile as tprofile

  report = {}
  for with_mask in (False, True):
    q, k, v, mask = make_qkv(device, dtype, with_mask=with_mask)
    F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # warm
    torch.cuda.synchronize()
    with tprofile(activities=[ProfilerActivity.CUDA]) as prof:
      F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
      torch.cuda.synchronize()
    names = [
      ev.key
      for ev in prof.key_averages()
      if "sdpa" in ev.key or "attention" in ev.key or "flash" in ev.key or "cudnn" in ev.key
    ]
    if names:
      report[f"mask={with_mask}"] = names
    else:
      ranked = sorted(prof.key_averages(), key=lambda e: -_event_time_total(e)[0])
      field = _event_time_total(ranked[0])[1] if ranked else None
      print(f"profiler event time field used: {field}", file=sys.stderr, flush=True)
      report[f"mask={with_mask}"] = [ev.key for ev in ranked[:5]]
  return report


def time_per_layer(device, dtype):
  """Median wall time of one attention call (the per-layer cost), per backend."""
  report = {}
  for with_mask in (False, True):
    q, k, v, mask = make_qkv(device, dtype, with_mask=with_mask)
    report[f"mask={with_mask}"] = {}
    for name, backend in BACKENDS.items():
      try:
        with sdpa_kernel([backend]):
          F.scaled_dot_product_attention(q, k, v, attn_mask=mask)  # warm
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
          t0 = time.perf_counter()
          with sdpa_kernel([backend]):
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
          torch.cuda.synchronize()
          times.append(time.perf_counter() - t0)
        report[f"mask={with_mask}"][name] = round(statistics.median(times) * 1e3, 3)
      except Exception as e:
        report[f"mask={with_mask}"][name] = f"unavailable: {type(e).__name__}"
  return report


def generate(pipe, **overrides):
  return pipe(
    PROMPT,
    height=SIZE,
    width=SIZE,
    num_steps=NUM_STEPS,
    seed=0,
    raise_on_caption_issues=False,
    snapback=False,
    **overrides,
  )[0]


def _diff_stats(img, ref):
  """Max pixel diff and pixels-changed percent of img vs ref (HWC uint8)."""
  diff = np.abs(np.asarray(img, np.int16) - np.asarray(ref, np.int16))
  changed_pct = float((diff > 0).any(axis=-1).mean() * 100)
  return {
    "max_pixel_diff_vs_ref": int(diff.max()),
    "pixels_changed_pct": round(changed_pct, 4),
  }


def a_b(pipe):
  """End-to-end A/B vs the mask-capable default (mem-efficient) reference.

  Reference: default dispatch with the block mask kept
  (``elide_uniform_attn_mask=False``), which runs EFFICIENT_ATTENTION.
  Every configuration runs inside try/except; a failure is recorded as
  "unavailable: <error>" and never aborts the run.
  """
  configs = [
    ("reference (auto, mask kept -> mem_efficient)",
     {"sdpa_backend": "auto", "elide_uniform_attn_mask": False}),
    ("elide_uniform_attn_mask alone (auto, elide on)",
     {"sdpa_backend": "auto", "elide_uniform_attn_mask": True}),
    ("sdpa_backend=flash + elide (mask removed)",
     {"sdpa_backend": "flash", "elide_uniform_attn_mask": True}),
    ("sdpa_backend=cudnn + elide (mask removed)",
     {"sdpa_backend": "cudnn", "elide_uniform_attn_mask": True}),
    ("sdpa_backend=cudnn, mask kept",
     {"sdpa_backend": "cudnn", "elide_uniform_attn_mask": False}),
  ]
  ref_name = configs[0][0]
  images = {}
  results = {}
  for name, overrides in configs:
    try:
      if name == ref_name:
        # Pin the reference to memory-efficient so cuDNN is not chosen by auto dispatch.
        with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
          images[name] = generate(pipe, **overrides)
      else:
        images[name] = generate(pipe, **overrides)
    except Exception as e:
      results[name] = f"unavailable: {type(e).__name__}: {e}"
  ref = images.get(ref_name)
  for name, _ in configs:
    if name in results:
      continue
    if name == ref_name:
      results[name] = "reference"
    elif ref is not None:
      results[name] = _diff_stats(images[name], ref)
    else:
      results[name] = "unavailable: reference run failed, no baseline to compare"
  return results


def main():
  assert torch.cuda.is_available(), "needs a GPU"
  device = torch.device("cuda")
  dtype = torch.bfloat16
  print("device", torch.cuda.get_device_name(0),
        "arch", torch.cuda.get_device_capability(0),
        "torch", torch.__version__, "cuda", torch.version.cuda, flush=True)

  avail = probe_availability(device, dtype)
  print("=== BACKEND AVAILABILITY (head_dim=256) ===", flush=True)
  print(json.dumps(avail, indent=2), flush=True)

  kernels = default_dispatched_kernel(device, dtype)
  print("=== DEFAULT DISPATCHED KERNELS ===", flush=True)
  print(json.dumps(kernels, indent=2), flush=True)

  timing = time_per_layer(device, dtype)
  print("=== PER-LAYER ATTENTION TIME (ms, median of 5) ===", flush=True)
  print(json.dumps(timing, indent=2), flush=True)

  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=dtype)
  ab = a_b(pipe)
  print("=== END-TO-END A/B (1024x1024, 12 steps, seed 0) ===", flush=True)
  print(json.dumps(ab, indent=2), flush=True)


if __name__ == "__main__":
  sys.exit(main())
