"""Fidelity check for ``fp8_linear`` across three prompts and two seeds.

Metrics vs a reference baseline image: max pixel diff, mean abs diff, PSNR.
Also compares two baseline runs to confirm the reference is deterministic.
"""

import json
import math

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
CONFIGS = [
  ("baseline_run1", {}),
  ("baseline_run2", {}),
  ("only_fp8_linear", {"fp8_linear": True}),
]


def metrics(a, b):
  x = np.asarray(a, np.float64)
  y = np.asarray(b, np.float64)
  d = np.abs(x - y)
  mse = float(((x - y) ** 2).mean())
  psnr = float("inf") if mse == 0 else 10 * math.log10(255.0**2 / mse)
  return {
    "max_abs": int(d.max()),
    "mean_abs": round(float(d.mean()), 4),
    "psnr_db": round(psnr, 2) if math.isfinite(psnr) else "inf",
    "frac_pixels_changed": round(float((d > 0).mean()), 4),
  }


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  out = {}
  for prompt_name, prompt in PROMPTS.items():
    out[prompt_name] = {}
    for seed in SEEDS:
      imgs = {}
      for label, overrides in CONFIGS:
        flags = {**OFF, **overrides}
        img = pipe(
          prompt,
          height=1024,
          width=1024,
          seed=seed,
          raise_on_caption_issues=False,
          snapback=False,
          **flags,
        )[0]
        imgs[label] = img
        print(f"prompt {prompt_name} seed {seed} {label} done", flush=True)
      ref = imgs["baseline_run1"]
      out[prompt_name][f"seed{seed}"] = {
        label: metrics(np.asarray(img), np.asarray(ref)) for label, img in imgs.items()
      }
  print("\n=== FIDELITY_JSON ===")
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
