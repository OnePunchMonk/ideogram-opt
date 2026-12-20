"""Grid for bench_solver.py. Usage: python bench/make_solver_grid.py results/solver_rtxpro6000_log.txt docs/diagrams/qualitative_solver.png"""
import base64, io, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
imgs = {}
for i, l in enumerate(lines):
  if l.startswith("IMG_BEGIN "):
    _, p, c = l.split(); body = []
    for m in lines[i + 1:]:
      if m.startswith("IMG_END"): break
      body.append(m.strip())
    imgs[(p, c)] = Image.open(io.BytesIO(base64.b64decode("".join(body))))
cfgs = ["euler12", "euler10", "euler8", "ab2_10"]
titles = {"euler12": "Euler, 12 steps (reference)", "euler10": "Euler, 10 steps (1.18x)", "euler8": "Euler, 8 steps (1.46x)", "ab2_10": "AB2, 10 steps"}
prompts = ["fox", "sign"]
fig, axes = plt.subplots(len(prompts), len(cfgs), figsize=(18, 9.6))
for r, p in enumerate(prompts):
  for c, cfg in enumerate(cfgs):
    ax = axes[r][c]; ax.imshow(imgs[(p, cfg)]); ax.set_xticks([]); ax.set_yticks([])
    if r == 0: ax.set_title(titles[cfg], fontsize=12)
    if c == 0: ax.set_ylabel(f"prompt: {p}", fontsize=12)
fig.suptitle("Same seed (0), RTX PRO 6000, 1024². Fewer steps and the multistep solver, vs 12-step Euler.", fontsize=13)
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=100)
print("wrote", sys.argv[2])
