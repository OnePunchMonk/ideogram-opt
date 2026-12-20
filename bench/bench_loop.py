"""Training-free depth-recurrence sweep for Ideogram-4.6-dev.

Runs the DiT with a layer schedule (repeats allowed) and compares each image to
the full 34-layer schedule at the same seed. Works against the base package or
the optimised package (its fast-path flags default on; the base package has none).
Reports latency, PSNR and max/mean pixel diff. Weights are NOT trained for
looping, so quality loss is expected; this measures how much.
"""
import argparse, json, statistics, time
import numpy as np
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

N = 34
rng = lambda a, b: list(range(a, b))


def schedules():
  full = rng(0, N)
  yield "full", full
  # Extra passes over a middle block (more compute, same weights).
  for a, b, k in [(8, 26, 2), (12, 22, 2), (12, 22, 3), (4, 30, 2)]:
    yield f"repeat_{a}-{b}_x{k}", rng(0, a) + rng(a, b) * k + rng(b, N)
  # Weight-tied: fewer unique layers, the block looped to keep depth 34.
  for a, b in [(10, 18), (8, 24)]:
    reps = (N - a - (N - b)) // (b - a)
    yield f"tied_{a}-{b}_x{reps}", rng(0, a) + rng(a, b) * reps + rng(b, N)
  # Cheaper: skip a middle block (the lower bound on what looping can recover).
  yield "skip_12-22", rng(0, 12) + rng(22, N)


def psnr(a, b):
  mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
  return float("inf") if mse == 0 else float(10 * np.log10(255**2 / mse))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--size", type=int, default=1024)
  ap.add_argument("--runs", type=int, default=2)
  ap.add_argument("--out", default="loop_out")
  a = ap.parse_args()
  import os; os.makedirs(a.out, exist_ok=True)
  prompts = {
    "fox": "a red fox standing in fresh snow at dawn, photograph",
    "market": "a wide editorial photo of a rain-soaked night market, neon signs in Chinese and English, steam rising from food stalls, a girl with a yellow umbrella looking at a menu board, 35mm film",
    "text": 'a bakery storefront with a hand-painted sign reading "FRESH BREAD DAILY"',
  }
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  tr = pipe.conditional_transformer
  kw = dict(height=a.size, width=a.size, seed=0, raise_on_caption_issues=False, snapback=False)
  res = {}
  for pname, prompt in prompts.items():
    ref = None
    for sname, sched in schedules():
      tr.layer_schedule = None if sname == "full" else sched
      pipe(prompt, **kw)  # warm
      ts, img = [], None
      for _ in range(a.runs):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        img = pipe(prompt, **kw)[0]
        torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
      arr = np.asarray(img)
      if sname == "full": ref = arr
      r = dict(layers_run=len(sched), median_s=round(statistics.median(ts), 3),
               psnr_vs_full=round(psnr(arr, ref), 2),
               max_px=int(np.abs(arr.astype(int) - ref.astype(int)).max()),
               mean_px=round(float(np.abs(arr.astype(int) - ref.astype(int)).mean()), 3))
      res[f"{pname}/{sname}"] = r
      img.save(f"{a.out}/{pname}__{sname}.png")
      print(json.dumps({f"{pname}/{sname}": r}), flush=True)
  print("device", torch.cuda.get_device_name(0))
  json.dump(res, open(f"{a.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
  main()
