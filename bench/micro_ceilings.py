"""Ceiling microbenchmarks for the next optimisation ideas (GPU, one model load).

1 fused FP8 MLP vs bf16 vs current dynamic FP8   2 SDPA flash vs sageattn (if installed)
3 VAE decode eager vs channels_last+compile      4 step-cache ceiling (rel L1 between steps)
5 offload_text_encoder: peak VRAM, time, equality
"""
import json, statistics, sys, time
import numpy as np, torch, torch.nn.functional as F
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline
from ideogram4.quantized_loading import dynamic_fp8_linear, prepare_dynamic_fp8_linear

FP8, FMAX = torch.float8_e4m3fn, 448.0
PROMPT = "a red fox standing in fresh snow at dawn, photograph"


def bench(fn, n=20):
  for _ in range(3): fn()
  torch.cuda.synchronize()
  ts = []
  for _ in range(n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
  return round(statistics.median(ts), 3)


def out(k, v): print("MICRO " + json.dumps({k: v}), flush=True)


@torch.compile
def quant(x):
  xf = x.float()
  s = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12) / FMAX
  return (xf / s).clamp(-FMAX, FMAX).to(FP8), s


def fused_fp8_mlp(x, w13, s13, w2, s2, fast):
  x2 = x.reshape(-1, x.shape[-1])
  xq, xs = quant(x2)
  h = torch._scaled_mm(xq, w13.t(), scale_a=xs, scale_b=s13.unsqueeze(0), out_dtype=x.dtype, use_fast_accum=fast)
  h1, h3 = h.chunk(2, dim=-1)
  a = F.silu(h1) * h3
  aq, as_ = quant(a)
  return torch._scaled_mm(aq, w2.t(), scale_a=as_, scale_b=s2.unsqueeze(0), out_dtype=x.dtype, use_fast_accum=fast)


def main():
  print("device", torch.cuda.get_device_name(0), flush=True)
  pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
  tr = pipe.conditional_transformer
  ff = tr.layers[0].feed_forward
  x = torch.randn(1, 4196, 4608, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    # 1. MLP variants (one block)
    for l in (ff.w1, ff.w2, ff.w3): prepare_dynamic_fp8_linear(l)
    ref = ff(x)
    out("mlp_bf16_ms", bench(lambda: ff(x)))
    out("mlp_fp8_current_ms", bench(lambda: ff(x, fp8_linear=True)))
    w13 = torch.cat([ff.w1._fp8_weight, ff.w3._fp8_weight]); s13 = torch.cat([ff.w1._fp8_weight_scale, ff.w3._fp8_weight_scale])
    w2, s2 = ff.w2._fp8_weight, ff.w2._fp8_weight_scale
    for fast in (False, True):
      y = fused_fp8_mlp(x, w13, s13, w2, s2, fast).reshape(ref.shape)
      rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
      out(f"mlp_fp8_fused_fast{int(fast)}_ms", bench(lambda: fused_fp8_mlp(x, w13, s13, w2, s2, fast)))
      out(f"mlp_fp8_fused_fast{int(fast)}_rel_err", round(rel, 5))
    # 2. attention
    q, k, v = (torch.randn(1, 18, 4196, 256, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out("sdpa_flash_ms", bench(lambda: F.scaled_dot_product_attention(q, k, v)))
    try:
      from sageattention import sageattn
      out("sageattn_ms", bench(lambda: sageattn(q, k, v, tensor_layout="HND")))
    except Exception as e:
      out("sageattn_ms", f"unavailable: {type(e).__name__}")
    # 3. VAE decode
    dec = pipe.autoencoder.decoder
    ch = pipe.conditional_transformer.config.in_channels // (pipe.config.patch_size ** 2)
    z = torch.randn(1, ch, 128, 128, device="cuda", dtype=torch.bfloat16)
    ref_img = dec(z)
    out("vae_decode_eager_ms", bench(lambda: dec(z), n=10))
    try:
      dec_cl = dec.to(memory_format=torch.channels_last)
      zc = z.contiguous(memory_format=torch.channels_last)
      cdec = torch.compile(dec_cl)
      y = cdec(zc)
      out("vae_decode_cl_compile_ms", bench(lambda: cdec(zc), n=10))
      out("vae_decode_cl_compile_maxdiff", round((y.float() - ref_img.float()).abs().max().item(), 4))
    except Exception as e:
      out("vae_decode_cl_compile_ms", f"error: {type(e).__name__}: {str(e)[:200]}")
    # 4. step-cache ceiling
    caps = {"h0": [], "hL": []}
    h1 = tr.layers[0].register_forward_hook(lambda m, i, o: caps["h0"].append(o.detach().clone()))
    h2 = tr.layers[-1].register_forward_hook(lambda m, i, o: caps["hL"].append(o.detach().clone()))
    pipe(PROMPT, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False)
    h1.remove(); h2.remove()
    rel = lambda a, b: ((a.float() - b.float()).abs().sum() / b.float().abs().sum()).item()
    res = [hl - h0 for h0, hl in zip(caps["h0"], caps["hL"])]
    out("stepcache_rel_h0_between_steps", [round(rel(caps["h0"][i], caps["h0"][i - 1]), 4) for i in range(1, len(res))])
    out("stepcache_rel_residual_between_steps", [round(rel(res[i], res[i - 1]), 4) for i in range(1, len(res))])
  # 5. offload
  def run(off):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter()
    img = pipe(PROMPT, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, offload_text_encoder=off)[0]
    torch.cuda.synchronize()
    return time.perf_counter() - t, torch.cuda.max_memory_allocated() / 1e9, img
  run(False)
  t0, p0, i0 = run(False); run(True); t1, p1, i1 = run(True); t2, p2, i2 = run(True)
  d = int(np.abs(np.asarray(i0, np.int16) - np.asarray(i1, np.int16)).max())
  out("offload", {"off_s": round(t0, 3), "off_peak_gb": round(p0, 2), "on_s": round(t1, 3), "on_peak_gb": round(p1, 2), "max_pixel_diff": d})


if __name__ == "__main__":
  sys.exit(main())
