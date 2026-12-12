"""Bounded RTX PRO 6000 report for the optional DiT W8A8 FP8 path."""

import json
import math
import statistics
import time

import numpy as np
import torch

from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline


PROMPTS = {
  "fox": "a red fox standing in fresh snow at dawn, photograph",
  "market": (
    "a wide editorial photo of a rain-soaked night market, neon signs in "
    "Chinese and English, steam rising from food stalls, a girl with a yellow "
    "umbrella looking at a menu board, shallow depth of field, 35mm film"
  ),
  "poster": (
    "a modern travel poster for Kyoto in spring, readable headline KYOTO, "
    "cherry blossoms, a red torii gate, clean geometric layout, cream paper"
  ),
}
SEEDS = [0, 1]
OFF = {
  "truncate_llm_encode": False,
  "precompute_llm_cond": False,
  "precompute_rotary": False,
  "elide_uniform_attn_mask": False,
  "llm_features_param_dtype": False,
  "precomputed_timesteps": False,
  "inference_mode_call": False,
  "fp8_linear": False,
}


def metrics(a, b):
  x = np.asarray(a, np.float64)
  y = np.asarray(b, np.float64)
  d = np.abs(x - y)
  mse = float(((x - y) ** 2).mean())
  psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
  return {
    "max_diff": int(d.max()),
    "mean_diff": round(float(d.mean()), 4),
    "psnr_db": round(psnr, 2) if math.isfinite(psnr) else "inf",
  }


def generate(pipe, prompt, seed, *, fp8):
  flags = {**OFF, "fp8_linear": fp8}
  return pipe(
    prompt,
    height=1024,
    width=1024,
    num_steps=12,
    seed=seed,
    raise_on_caption_issues=False,
    snapback=False,
    **flags,
  )[0]


def timed_generate(pipe, prompt, seed, *, fp8):
  torch.cuda.synchronize()
  start = time.perf_counter()
  image = generate(pipe, prompt, seed, fp8=fp8)
  torch.cuda.synchronize()
  return time.perf_counter() - start, image


def main():
  assert torch.cuda.is_available(), "needs a GPU"
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)

  results = {}
  times = {"baseline": [], "fp8_linear": []}
  for prompt_name, prompt in PROMPTS.items():
    results[prompt_name] = {}
    for seed in SEEDS:
      # Warm each path once; the following timed generation is the reported one.
      generate(pipe, prompt, seed, fp8=False)
      baseline_s, baseline = timed_generate(pipe, prompt, seed, fp8=False)
      generate(pipe, prompt, seed, fp8=True)
      fp8_s, fp8 = timed_generate(pipe, prompt, seed, fp8=True)
      times["baseline"].append(baseline_s)
      times["fp8_linear"].append(fp8_s)
      results[prompt_name][f"seed{seed}"] = {
        "baseline_s": round(baseline_s, 4),
        "fp8_linear_s": round(fp8_s, 4),
        "speedup": round(baseline_s / fp8_s, 4),
        "fidelity": metrics(fp8, baseline),
      }
      print(
        json.dumps({prompt_name: {f"seed{seed}": results[prompt_name][f"seed{seed}"]}}),
        flush=True,
      )

  baseline_median = statistics.median(times["baseline"])
  fp8_median = statistics.median(times["fp8_linear"])
  summary = {
    "device": torch.cuda.get_device_name(0),
    "settings": "bf16, 1024x1024, 12 steps, CFG-free, all existing flags off",
    "median_baseline_s": round(baseline_median, 4),
    "median_fp8_linear_s": round(fp8_median, 4),
    "median_speedup": round(baseline_median / fp8_median, 4),
    "cases": results,
  }
  print("\n=== FP8_REPORT_JSON ===")
  print(json.dumps(summary, indent=2))


if __name__ == "__main__":
  main()
