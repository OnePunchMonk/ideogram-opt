"""Side-by-side grid of baseline vs lossy outputs. Reads JPEGs decoded from results/qualitative_log.txt."""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

src = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
cfgs = ["baseline", "truncate", "elide", "all_on"]
titles = {"baseline": "baseline (all off)", "truncate": "truncate (W1) only",
          "elide": "elide mask (W4) only", "all_on": "all on"}
prompts = ["fox", "sign"]
fig, axes = plt.subplots(len(prompts), len(cfgs), figsize=(16, 8.4))
for r, p in enumerate(prompts):
  for c, cfg in enumerate(cfgs):
    ax = axes[r][c]
    ax.imshow(Image.open(src / f"{p}_{cfg}.jpg"))
    ax.set_xticks([]); ax.set_yticks([])
    if r == 0:
      ax.set_title(titles[cfg], fontsize=12)
    if c == 0:
      ax.set_ylabel(f"prompt: {p}", fontsize=12)
fig.suptitle("Same seed (0), same prompt. Lossy configs keep composition and text; they change fine texture (see pixel metrics).", fontsize=13)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)
