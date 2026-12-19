"""Measured A/B for Ideogram-4.6-dev fast-path flags. Loads the model once.

Configs: baseline (all flags off), each flag alone on, all flags on.
Outputs: per-config median latency, peak memory, max pixel diff vs baseline,
and torch.profiler tables for baseline and all-on.
"""

import json
import statistics
import sys
import time

import numpy as np
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

FLAGS = [
  "truncate_llm_encode",
  "precompute_llm_cond",
  "precompute_rotary",
  "elide_uniform_attn_mask",
  "llm_features_param_dtype",
  "precomputed_timesteps",
  "inference_mode_call",
  "fp8_linear",
  "fuse_swiglu",
]
PROMPTS = {
  "short": "a red fox standing in fresh snow at dawn, photograph",
  "medium": (
    "a wide editorial photo of a rain-soaked night market, neon signs in "
    "Chinese and English, steam rising from food stalls, a girl with a yellow "
    "umbrella looking at a menu board, shallow depth of field, 35mm film"
  ),
}
RUNS = 3
SIZE = 1024


def configs():
  off = {f: False for f in FLAGS}
  yield "baseline_all_off", off
  for f in FLAGS:
    yield f"only_{f}", {**off, f: True}
  yield "all_on", {f: True for f in FLAGS}


def generate(pipe, prompt, flags, seed=0):
  return pipe(
    prompt,
    height=SIZE,
    width=SIZE,
    seed=seed,
    raise_on_caption_issues=False,
    snapback=False,
    **flags,
  )[0]


def timed(pipe, prompt, flags):
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  img = generate(pipe, prompt, flags)
  torch.cuda.synchronize()
  return time.perf_counter() - t0, img


def profile(pipe, prompt, flags, label, out):
  from torch.profiler import ProfilerActivity, profile as tprofile

  generate(pipe, prompt, flags)  # warm
  torch.cuda.synchronize()
  with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    generate(pipe, prompt, flags)
    torch.cuda.synchronize()
  table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
  print(f"\n=== PROFILE {label} ===\n{table}", flush=True)
  with open(out, "w") as fh:
    fh.write(table)


def main():
  assert torch.cuda.is_available(), "needs a GPU"
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  results = {}
  for name, prompt in PROMPTS.items():
    base_img = None
    results[name] = {}
    for label, flags in configs():
      generate(pipe, prompt, flags)  # warm-up, not timed
      torch.cuda.reset_peak_memory_stats()
      times, img = [], None
      for _ in range(RUNS):
        dt, img = timed(pipe, prompt, flags)
        times.append(dt)
      peak_gb = torch.cuda.max_memory_allocated() / 1e9
      if label == "baseline_all_off":
        base_img = img
      diff = (
        int(np.abs(np.asarray(img, np.int16) - np.asarray(base_img, np.int16)).max())
        if base_img is not None
        else None
      )
      med = statistics.median(times)
      results[name][label] = {
        "median_s": round(med, 3),
        "runs_s": [round(x, 3) for x in times],
        "peak_gb": round(peak_gb, 2),
        "max_pixel_diff_vs_baseline": diff,
      }
      print(json.dumps({name: {label: results[name][label]}}), flush=True)
    base = results[name]["baseline_all_off"]["median_s"]
    for label, r in results[name].items():
      r["speedup_vs_baseline"] = round(base / r["median_s"], 4)
    profile(pipe, prompt, {f: False for f in FLAGS}, f"{name} baseline",
            f"/tmp/prof_{name}_baseline.txt")
    profile(pipe, prompt, {f: True for f in FLAGS}, f"{name} all_on",
            f"/tmp/prof_{name}_all_on.txt")
  print("\n=== SUMMARY_JSON ===")
  print(json.dumps(results, indent=2))


if __name__ == "__main__":
  sys.exit(main())
