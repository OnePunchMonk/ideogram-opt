"""A/B bench for the compile_transformer / cuda_graphs flags (GPU, HF Jobs).

Loads the model once on CUDA bf16 and compares, at 1024x1024, 12 steps, CFG-free,
same seed:

  reference      all seven existing flags on, new flags off (the current fast path)
  compile        reference + compile_transformer
  graphs         reference + cuda_graphs
  compile_graphs reference + both

Reports per config: median wall time over RUNS runs, derived per-step time
(total / num_steps), marginal per-step time ((median(steps=12) - median(steps=1))
/ (12 - 1), which excludes the one-off LLM encode and VAE decode), peak memory,
and max pixel diff vs the reference output at the same seed. Also prints the
packed sequence length L and dumps profiler kernel tables for the reference and
compile_graphs configs.

Run on the GPU machine with: python bench/bench_compile_graphs.py
"""

import json
import statistics
import sys
import time

import numpy as np
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

CURRENT_FLAGS = [
  "truncate_llm_encode",
  "precompute_llm_cond",
  "precompute_rotary",
  "elide_uniform_attn_mask",
  "llm_features_param_dtype",
  "precomputed_timesteps",
  "inference_mode_call",
]
NEW_FLAGS = ["compile_transformer", "cuda_graphs"]
PROMPT = "a red fox standing in fresh snow at dawn, photograph"
RUNS = 3
SIZE = 1024
STEPS = 12
SEED = 0


def configs():
  base = {f: True for f in CURRENT_FLAGS}
  yield "reference", {**base}
  yield "compile", {**base, "compile_transformer": True}
  yield "graphs", {**base, "cuda_graphs": True}
  yield "compile_graphs", {**base, "compile_transformer": True, "cuda_graphs": True}


def generate(pipe, flags, num_steps=STEPS, seed=SEED):
  return pipe(
    PROMPT,
    height=SIZE,
    width=SIZE,
    num_steps=num_steps,
    seed=seed,
    raise_on_caption_issues=False,
    snapback=False,
    **flags,
  )[0]


def timed(pipe, flags, num_steps=STEPS):
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  img = generate(pipe, flags, num_steps=num_steps)
  torch.cuda.synchronize()
  return time.perf_counter() - t0, img


def profile(pipe, flags, label, out):
  from torch.profiler import ProfilerActivity, profile as tprofile

  generate(pipe, flags)  # warm
  torch.cuda.synchronize()
  with tprofile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    generate(pipe, flags)
    torch.cuda.synchronize()
  table = prof.key_averages().table(sort_by="cuda_time_total", row_limit=25)
  print(f"\n=== PROFILE {label} ===\n{table}", flush=True)
  with open(out, "w") as fh:
    fh.write(table)


def main():
  assert torch.cuda.is_available(), "needs a GPU"
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)

  inputs = pipe._build_inputs([PROMPT], [[]], height=SIZE, width=SIZE)
  cond_len = inputs["cond_len"]
  print(f"cond_len={cond_len} num_image_tokens={inputs['num_image_tokens']} "
        f"L={cond_len + inputs['num_image_tokens']}", flush=True)

  results = {}
  ref_img = None
  for label, flags in configs():
    generate(pipe, flags)  # warm-up (also triggers compile/capture), not timed
    torch.cuda.reset_peak_memory_stats()
    times, img = [], None
    for _ in range(RUNS):
      dt, img = timed(pipe, flags)
      times.append(dt)
    # Marginal per-step cost: difference between 12 and 1 step at the same seed,
    # which removes the one-off text encode and VAE decode.
    one_step, _ = timed(pipe, flags, num_steps=1)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    if label == "reference":
      ref_img = img
    diff = int(np.abs(np.asarray(img, np.int16) - np.asarray(ref_img, np.int16)).max())
    med = statistics.median(times)
    results[label] = {
      "median_s": round(med, 3),
      "runs_s": [round(x, 3) for x in times],
      "per_step_s": round(med / STEPS, 4),
      "marginal_per_step_s": round((med - one_step) / (STEPS - 1), 4),
      "one_step_s": round(one_step, 3),
      "peak_gb": round(peak_gb, 2),
      "max_pixel_diff_vs_reference": diff,
    }
    print(json.dumps({label: results[label]}), flush=True)

  profile(pipe, dict(configs())["reference"], "reference", "/tmp/prof_cg_reference.txt")
  profile(pipe, dict(configs())["compile_graphs"], "compile_graphs", "/tmp/prof_cg_both.txt")

  print("\n=== SUMMARY_JSON ===")
  print(json.dumps(results, indent=2))


if __name__ == "__main__":
  sys.exit(main())
