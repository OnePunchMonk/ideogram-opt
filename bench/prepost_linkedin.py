"""Pre vs post images for 4 prompts (GPU). pre = all seven flags off; post = seven on + fp8_fused_mlp + compile. Prints JPEGs + timings."""
import ast, base64, io, json, statistics, sys, time
import numpy as np, torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

src = open("/code/probe_root_cause.py").read()
P = None
for node in ast.walk(ast.parse(src)):
  if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "PROMPTS":
    P = ast.literal_eval(node.value); break
PROMPTS = {"shopfront": P["shopfront"], "poster": P["poster_text"], "fox": P["fox"],
           "sign": 'a weathered wooden sign above a cafe door that reads "OPEN LATE", warm evening light, photograph'}
OFF = dict(truncate_llm_encode=False, precompute_llm_cond=False, precompute_rotary=False, elide_uniform_attn_mask=False,
           llm_features_param_dtype=False, precomputed_timesteps=False, inference_mode_call=False)
CFGS = {"pre": OFF, "post": dict(fp8_fused_mlp=True, compile_transformer=True)}  # post: seven flags default on


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  for pn, prompt in PROMPTS.items():
    ref = None
    for label, flags in CFGS.items():
      gen = lambda: pipe(prompt, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0]
      gen(); ts = []
      for _ in range(3):
        torch.cuda.synchronize(); t = time.perf_counter(); img = gen(); torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
      a = np.asarray(img, np.float64)
      if ref is None: ref = a
      mse = np.mean((a - ref) ** 2); psnr = None if mse == 0 else round(float(10 * np.log10(255.0 ** 2 / mse)), 2)
      print("RESULT " + json.dumps({"prompt": pn, "config": label, "median_s": round(statistics.median(ts), 3), "psnr_vs_pre": psnr}), flush=True)
      buf = io.BytesIO(); img.convert("RGB").save(buf, "PNG")
      print(f"IMG_BEGIN {pn} {label}", flush=True); print(base64.b64encode(buf.getvalue()).decode(), flush=True); print("IMG_END", flush=True)


if __name__ == "__main__":
  sys.exit(main())
