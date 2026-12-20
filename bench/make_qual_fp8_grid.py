"""Grid: reference vs fp8_fused_mlp vs +compile. Usage: python bench/make_qual_fp8_grid.py results/qual_fp8_fused_rtxpro6000_log.txt docs/diagrams/qualitative_fp8_fused.png"""
import base64, io, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
imgs = {}
for i, l in enumerate(lines):
  if l.startswith("IMG_BEGIN "):
    _, p, c = l.split()
    body = []
    for m in lines[i + 1:]:
      if m.startswith("IMG_END"):
        break
      body.append(m.strip())
    imgs[(p, c)] = Image.open(io.BytesIO(base64.b64decode("".join(body))))
cfgs = ["reference", "fp8_fused_mlp", "fp8_fused_mlp_compile"]
titles = {"reference": "reference (seven flags)", "fp8_fused_mlp": "fp8_fused_mlp (1.21x)", "fp8_fused_mlp_compile": "fp8_fused_mlp + compile (1.42x)"}
prompts = ["fox", "sign"]
fig, axes = plt.subplots(len(prompts), len(cfgs), figsize=(14, 9.4))
for r, p in enumerate(prompts):
  for c, cfg in enumerate(cfgs):
    ax = axes[r][c]; ax.imshow(imgs[(p, cfg)]); ax.set_xticks([]); ax.set_yticks([])
    if r == 0: ax.set_title(titles[cfg], fontsize=12)
    if c == 0: ax.set_ylabel(f"prompt: {p}", fontsize=12)
fig.suptitle("Same seed (0), RTX PRO 6000, 1024². Fused FP8 changes fine texture; compare composition and text.", fontsize=13)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=120)
print("wrote", sys.argv[2])
