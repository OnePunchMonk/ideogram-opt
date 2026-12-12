"""Grids of baseline vs each config for the detailed eval prompts (2 prompts per grid image)."""
import sys, pathlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
prompts = ["shopfront", "recipe_card", "poster_text", "mountain_scene", "product_label", "crowd_detail", "menu_board", "interior_detail"]
cfgs = ["baseline", "truncate", "elide", "all_on"]
for g in range(0, len(prompts), 4):
    group = prompts[g:g+4]
    fig, axes = plt.subplots(len(group), 4, figsize=(16, 4.1 * len(group)))
    for r, p in enumerate(group):
        for c, cfg in enumerate(cfgs):
            ax = axes[r][c]; ax.imshow(Image.open(src / f"{p}_{cfg}.jpg")); ax.set_xticks([]); ax.set_yticks([])
            if r == 0: ax.set_title(cfg, fontsize=12)
            if c == 0: ax.set_ylabel(p, fontsize=12)
    fig.suptitle("Detailed prompts, seed 0", fontsize=13)
    fig.tight_layout()
    dest = out.parent / f"{out.stem}_{g//4+1}{out.suffix}"
    fig.savefig(dest, dpi=100); print("wrote", dest)
