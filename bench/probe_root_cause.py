"""Root-cause probes for W1 (truncate_llm_encode) and W4 (elide_uniform_attn_mask), plus VAE decode timing.
Configs compared against baseline (default SDPA) and baseline-with-math (SDPA math backend forced):
  - baseline_math / truncate_math / elide_math: same SDPA backend forced everywhere. Match => logic-equivalent, diff is kernel choice.
  - baseline_noise: bf16-scale noise added to text features. Shows how sensitive the image is to tiny numeric changes.
"""
import json, statistics, time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from ideogram4.pipeline_ideogram4_6 import Ideogram4_6Pipeline

PROMPTS = {
  "fox": "a red fox standing in fresh snow at dawn, photograph",
  "shopfront": "A rainy evening street in a European market town. A three-storey brick building with white sash windows; the ground floor has a green-painted wooden shopfront with a hand-painted gold sign reading 'BLUE HARBOUR BOOKS - EST. 1902'. A cyclist in a yellow raincoat passes on the wet cobbles.",
  "poster_text": "A vintage travel poster for 'VISIT LISBON' in art-deco typography, cream background, a tram in cobalt blue climbing a steep yellow street, terracotta rooftops, small caption at the bottom reading 'Lisboa - Portugal - 1938'.",
}
OFF = dict(truncate_llm_encode=False, precompute_llm_cond=False, precompute_rotary=False,
           elide_uniform_attn_mask=False, llm_features_param_dtype=False,
           precomputed_timesteps=False, inference_mode_call=False)
ALL = {k: True for k in OFF}
# (name, flag overrides, use math backend, add noise)
CONFIGS = [
  ("baseline",       {},                                   False, 0.0),
  ("baseline_math",  {},                                   True,  0.0),
  ("truncate_math",  {"truncate_llm_encode": True},        True,  0.0),
  ("elide_math",     {"elide_uniform_attn_mask": True},    True,  0.0),
  ("truncate",       {"truncate_llm_encode": True},        False, 0.0),
  ("elide",          {"elide_uniform_attn_mask": True},    False, 0.0),
  ("baseline_noise", {},                                   False, 2 ** -8),
]

def metrics(a, b):
    d = np.abs(a.astype(np.float32) - b.astype(np.float32))
    return dict(max_abs=int(d.max()), mean_abs=round(float(d.mean()), 3),
                pixels_changed_pct=round(float((d.max(axis=2) > 0).mean() * 100), 2))

pipe = Ideogram4_6Pipeline.from_pretrained(device="cuda", dtype=torch.bfloat16)
orig_encode = pipe._encode_text
noise = {"eps": 0.0}
def noisy_encode(*a, **k):
    out = orig_encode(*a, **k)
    if noise["eps"] == 0.0:
        return out
    g = torch.Generator(device=out.device).manual_seed(123)
    scale = out.abs().mean() * noise["eps"]
    return out + scale * torch.randn(out.shape, generator=g, device=out.device, dtype=out.dtype)
pipe._encode_text = noisy_encode

for pname, prompt in PROMPTS.items():
    imgs = {}
    for name, ov, math_only, eps in CONFIGS:
        noise["eps"] = eps
        flags = {**OFF, **ov}
        if math_only:
            with sdpa_kernel(SDPBackend.MATH):
                out = pipe(prompt, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0]
        else:
            out = pipe(prompt, height=1024, width=1024, seed=0, raise_on_caption_issues=False, snapback=False, **flags)[0]
        imgs[name] = np.asarray(out.convert("RGB"))
    noise["eps"] = 0.0
    pairs = [("truncate_math", "baseline_math"), ("elide_math", "baseline_math"), ("baseline_math", "baseline"),
             ("truncate", "baseline"), ("elide", "baseline"), ("baseline_noise", "baseline")]
    for c, ref in pairs:
        print("ROW", json.dumps(dict(prompt=pname, compare=f"{c} vs {ref}", **metrics(imgs[ref], imgs[c]))), flush=True)

# VAE decode timing at 1024x1024 (64x64 latent grid)
latent_dim = pipe.conditional_transformer.config.in_channels
z = torch.randn(1, 4096, latent_dim, device="cuda", dtype=torch.float32)
for _ in range(2):
    pipe._decode(z, grid_h=64, grid_w=64)
torch.cuda.synchronize()
times = []
for _ in range(5):
    t0 = time.perf_counter(); pipe._decode(z, grid_h=64, grid_w=64); torch.cuda.synchronize()
    times.append(time.perf_counter() - t0)
print("VAE_DECODE_1024", json.dumps(dict(median_s=round(statistics.median(times), 4), runs=len(times))), flush=True)
print("PROBE_DONE", flush=True)
