"""Ceiling probes: NVFP4 (torchao) MLP and SageAttention at head_dim 256 (GPU, no model load)."""
import copy, json, statistics, sys
import torch, torch.nn as nn, torch.nn.functional as F


def out(k, v): print("MICRO " + json.dumps({k: v}, default=str), flush=True)


def bench(fn, n=20):
  for _ in range(3): fn()
  torch.cuda.synchronize(); ts = []
  for _ in range(n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
  return round(statistics.median(ts), 3)


class MLP(nn.Module):
  def __init__(s, d=4608, h=12288):
    super().__init__(); s.w1 = nn.Linear(d, h, bias=False); s.w2 = nn.Linear(h, d, bias=False); s.w3 = nn.Linear(d, h, bias=False)
  def forward(s, x): return s.w2(F.silu(s.w1(x)) * s.w3(x))


def main():
  print("device", torch.cuda.get_device_name(0), "torch", torch.__version__, flush=True)
  torch.manual_seed(0)
  mlp = MLP().cuda().bfloat16().eval()
  x = torch.randn(1, 4196, 4608, device="cuda", dtype=torch.bfloat16)
  with torch.no_grad():
    ref = mlp(x); out("mlp_bf16_ms", bench(lambda: mlp(x)))
    try:
      import torchao
      out("torchao", torchao.__version__)
      from torchao.quantization import quantize_
      from torchao.prototype.mx_formats.inference_workflow import NVFP4DynamicActivationNVFP4WeightConfig
      for kw in ({"use_triton_kernel": True}, {"use_triton_kernel": False}):
        try:
          q = copy.deepcopy(mlp)
          quantize_(q, NVFP4DynamicActivationNVFP4WeightConfig(**kw))
          y = q(x)
          rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
          out(f"mlp_nvfp4_{kw}_ms", bench(lambda: q(x))); out(f"mlp_nvfp4_{kw}_rel_err", round(rel, 4))
          qc = torch.compile(q); qc(x)
          out(f"mlp_nvfp4_{kw}_compiled_ms", bench(lambda: qc(x)))
        except Exception as e:
          out(f"mlp_nvfp4_{kw}", f"error: {type(e).__name__}: {str(e)[:300]}")
    except Exception as e:
      out("nvfp4", f"unavailable: {type(e).__name__}: {str(e)[:300]}")
    q_, k_, v_ = (torch.randn(1, 18, 4196, 256, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    refa = F.scaled_dot_product_attention(q_, k_, v_)
    out("sdpa_flash_ms", bench(lambda: F.scaled_dot_product_attention(q_, k_, v_)))
    try:
      from sageattention import sageattn
      y = sageattn(q_, k_, v_, tensor_layout="HND", is_causal=False)
      rel = ((y.float() - refa.float()).norm() / refa.float().norm()).item()
      out("sageattn_ms", bench(lambda: sageattn(q_, k_, v_, tensor_layout="HND"))); out("sageattn_rel_err", round(rel, 4))
    except Exception as e:
      out("sageattn", f"error: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
  sys.exit(main())
