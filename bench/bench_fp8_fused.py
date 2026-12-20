"""A/B: seven original flags (reference) vs + fp8_fused_mlp, 1024^2, 12 steps, seed 0 (GPU)."""
import json, statistics, sys, time
import numpy as np, torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

PROMPTS = {
  "short": "a red fox standing in fresh snow at dawn, photograph",
  "medium": ("a wide editorial photo of a rain-soaked night market, neon signs in Chinese and English, "
             "steam rising from food stalls, a girl with a yellow umbrella looking at a menu board, "
             "shallow depth of field, 35mm film"),
}
CFGS = {"reference": {}, "fp8_fused_mlp": {"fp8_fused_mlp": True},
        "fp8_fused_mlp+compile": {"fp8_fused_mlp": True, "compile_transformer": True}}


def gen(pipe, prompt, flags):
  return pipe(prompt, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0]


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  for pn, prompt in PROMPTS.items():
    ref_img = None
    for label, flags in CFGS.items():
      gen(pipe, prompt, flags)
      torch.cuda.reset_peak_memory_stats(); ts = []
      for _ in range(3):
        torch.cuda.synchronize(); t = time.perf_counter(); img = gen(pipe, prompt, flags); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
      if ref_img is None: ref_img = img
      a, b = np.asarray(img, np.int16), np.asarray(ref_img, np.int16)
      print("RESULT " + json.dumps({"prompt": pn, "config": label, "median_s": round(statistics.median(ts), 3),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "max_pixel_diff": int(np.abs(a - b).max()),
            "pixels_changed_pct": round(float((np.abs(a - b).max(-1) > 0).mean() * 100), 2)}), flush=True)
      if pn == "short": img.save(f"/tmp/{label.replace('+','_')}.png")


if __name__ == "__main__":
  sys.exit(main())
