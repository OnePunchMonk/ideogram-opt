"""Three checks on RTX PRO 6000, bf16, 1024x1024:
A. W1 feature-level: Qwen text features with truncation vs full run, at LLM text positions.
B. Integrated flags (merged branch): timing and pixel diff vs reference, fox prompt, seed 0.
C. GEMM microbench: bf16 vs FP8 rowwise (torch._scaled_mm) for the DiT SwiGLU up-projection shape."""
import json, statistics, time
import numpy as np
import torch
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline
from ideogram4.constants import LLM_TOKEN_INDICATOR

OFF = dict(truncate_llm_encode=False, precompute_llm_cond=False, precompute_rotary=False,
           elide_uniform_attn_mask=False, llm_features_param_dtype=False,
           precomputed_timesteps=False, inference_mode_call=False,
           compile_transformer=False, cuda_graphs=False, sdpa_backend=False, fp8_linear=False)
PROMPT = "a red fox standing in fresh snow at dawn, photograph"
pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)

# A. W1 feature-level
inputs = pipe._build_inputs([PROMPT], [[]], height=1024, width=1024)
kw = dict(cond_len=inputs["cond_len"], single_stack_reshape=True)
with torch.no_grad():
    full = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"], truncate_llm_encode=False, **kw)
    trunc = pipe._encode_text(inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"], truncate_llm_encode=True, **kw)
mask = (inputs["indicator"] == LLM_TOKEN_INDICATOR)
f, t = full[mask].float(), trunc[mask].float()
d = (f - t).abs()
print("W1_FEATURES", json.dumps(dict(
    cond_len=int(inputs["cond_len"]), llm_positions=int(mask.sum()),
    max_abs=float(d.max()), mean_abs=float(d.mean()),
    feature_absmax=float(f.abs().max()), rel_max=float(d.max() / f.abs().max()))), flush=True)

# B. Integrated flags
CONFIGS = {
  "reference": {},
  "compile_transformer": {"compile_transformer": True},
  "cuda_graphs": {"cuda_graphs": True},
  "sdpa flash + elide": {"sdpa_backend": "flash", "elide_uniform_attn_mask": True},
  "fp8_linear": {"fp8_linear": True},
}
ref = None
for name, ov in CONFIGS.items():
  flags = {**OFF, **ov}
  img = np.asarray(pipe(PROMPT, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0].convert("RGB")).astype(np.int16)
  if ref is None:
    ref = img
  times = []
  for _ in range(2):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    pipe(PROMPT, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)
    torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
  dd = np.abs(img - ref)
  print("INTEGRATED", json.dumps(dict(config=name, median_s=round(statistics.median(times), 3),
        max_diff=int(dd.max()), pixels_changed_pct=round(float((dd.max(axis=2) > 0).mean() * 100), 2))), flush=True)

# C. GEMM microbench, M=4196, K=4608, N=12288
M, K, N = 4196, 4608, 12288
a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
b = torch.randn(K, N, device="cuda", dtype=torch.bfloat16)
def bench(fn, iters=20):
  for _ in range(3): fn()
  torch.cuda.synchronize(); ts = []
  for _ in range(iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e))
  return statistics.median(ts)
bf16_ms = bench(lambda: a @ b)
res = dict(shape=[M, K, N], bf16_ms=round(bf16_ms, 3))
try:
  a8 = a.to(torch.float8_e4m3fn)
  b8 = b.t().contiguous().t().to(torch.float8_e4m3fn)
  sa = torch.ones(M, 1, device="cuda", dtype=torch.float32)
  sb = torch.ones(1, N, device="cuda", dtype=torch.float32)
  fp8_ms = bench(lambda: torch._scaled_mm(a8, b8, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16))
  res.update(fp8_rowwise_ms=round(fp8_ms, 3), fp8_speedup=round(bf16_ms / fp8_ms, 3))
except Exception as ex:
  res["fp8_error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
print("GEMM", json.dumps(res), flush=True)
print("GPU_ROUND_DONE", flush=True)
