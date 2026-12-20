"""Euler vs 2nd-order multistep (AB2) at fewer steps (GPU): time, PSNR and pixel diff vs 12-step Euler; prints JPEGs.

The AB2 solver (`multistep_solver`, z + d*((1 + r/2) v - (r/2) v_prev), r = d / d_prev, first step Euler) was measured
worse than Euler and removed from the pipeline. Without that flag the pipeline call below raises TypeError; drop the
`multistep_solver=ms` argument and the ab2_* configs to rerun only the Euler step sweep.
"""
import base64, io, json, statistics, sys, time
import numpy as np, torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

PROMPTS = {
  "fox": "a red fox standing in fresh snow at dawn, photograph",
  "sign": 'a weathered wooden sign above a cafe door that reads "OPEN LATE", warm evening light, photograph',
}
CFGS = [("euler12", 12, False), ("ab2_12", 12, True), ("euler10", 10, False), ("ab2_10", 10, True),
        ("euler9", 9, False), ("ab2_9", 9, True), ("euler8", 8, False), ("ab2_8", 8, True)]


def psnr(a, b):
  mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
  return float("inf") if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 2)


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  for pn, prompt in PROMPTS.items():
    ref = None
    for label, steps, ms in CFGS:
      gen = lambda: pipe(prompt, height=1024, width=1024, num_steps=steps, seed=0, multistep_solver=ms,
                         raise_on_caption_issues=False, snapback=False)[0]
      gen(); ts = []
      for _ in range(3):
        torch.cuda.synchronize(); t = time.perf_counter(); img = gen(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
      if ref is None: ref = img
      a, b = np.asarray(img, np.int16), np.asarray(ref, np.int16)
      print("RESULT " + json.dumps({"prompt": pn, "config": label, "steps": steps, "median_s": round(statistics.median(ts), 3),
            "psnr_vs_euler12": psnr(img, ref), "max_pixel_diff": int(np.abs(a - b).max())}), flush=True)
      buf = io.BytesIO(); img.convert("RGB").save(buf, "JPEG", quality=88)
      print(f"IMG_BEGIN {pn} {label}", flush=True); print(base64.b64encode(buf.getvalue()).decode(), flush=True); print("IMG_END", flush=True)


if __name__ == "__main__":
  sys.exit(main())
