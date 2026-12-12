"""Grid of baseline vs each config for the text-heavy eval prompts."""
import sys, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
prompts = ["shopfront", "recipe_card", "poster_text"]
cfgs = ["baseline", "truncate", "elide", "all_on"]
fig, axes = plt.subplots(len(prompts), 4, figsize=(16, 13))
for r, p in enumerate(prompts):
    for c, cfg in enumerate(cfgs):
        ax = axes[r][c]; ax.imshow(Image.open(src / f"{p}_{cfg}.jpg")); ax.set_xticks([]); ax.set_yticks([])
        if r == 0: ax.set_title(cfg, fontsize=12)
        if c == 0: ax.set_ylabel(p, fontsize=12)
fig.suptitle("Detailed text-heavy prompts, seed 0: does the lettering survive?", fontsize=13)
fig.tight_layout(); fig.savefig(out, dpi=110); print("wrote", out)
