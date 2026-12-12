"""Fidelity check: is baseline deterministic, and how far do fast flags move the image?

Metrics vs a reference baseline image: max pixel diff, mean abs diff, PSNR.
Also compares latents-free outputs at seeds 0 and 1 to see whether differences grow.
"""

import json
import math

import numpy as np
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

PROMPT = "a red fox standing in fresh snow at dawn, photograph"
SEEDS = [0, 1]
OFF = {
  "truncate_llm_encode": False,
  "precompute_llm_cond": False,
  "precompute_rotary": False,
  "elide_uniform_attn_mask": False,
  "llm_features_param_dtype": False,
  "precomputed_timesteps": False,
  "inference_mode_call": False,
}
CONFIGS = [
  ("baseline_run1", {}),
  ("baseline_run2", {}),
  ("only_truncate_llm_encode", {"truncate_llm_encode": True}),
  ("only_elide_uniform_attn_mask", {"elide_uniform_attn_mask": True}),
  ("all_on", {k: True for k in OFF}),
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
  refs = {}
  for seed in SEEDS:
    imgs = {}
    for label, overrides in CONFIGS:
      flags = {**OFF, **overrides}
      img = pipe(
        PROMPT,
        height=1024,
        width=1024,
        seed=seed,
        raise_on_caption_issues=False,
        snapback=False,
        **flags,
      )[0]
      imgs[label] = img
      print(f"seed {seed} {label} done", flush=True)
    ref = imgs["baseline_run1"]
    out[f"seed{seed}"] = {
      label: metrics(np.asarray(img), np.asarray(ref)) for label, img in imgs.items()
    }
    refs[seed] = ref
  print("\n=== FIDELITY_JSON ===")
  print(json.dumps(out, indent=2))


if __name__ == "__main__":
  main()
