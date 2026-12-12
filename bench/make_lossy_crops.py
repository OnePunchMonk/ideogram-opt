"""Find where baseline and lossy outputs differ most, and show zoomed crops of that region."""
import sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
prompts = ["fox", "sign"]
fig, axes = plt.subplots(len(prompts), 3, figsize=(13, 9))
for r, p in enumerate(prompts):
    base = np.asarray(Image.open(src / f"{p}_baseline.jpg").convert("RGB")).astype(np.int16)
    lossy = np.asarray(Image.open(src / f"{p}_all_on.jpg").convert("RGB")).astype(np.int16)
    diff = np.abs(base - lossy).max(axis=2).astype(np.float32)
    # 64x64 block with the largest mean diff
    k = 64
    H, W = diff.shape
    blocks = diff[: H // k * k, : W // k * k].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
    by, bx = np.unravel_index(np.argmax(blocks), blocks.shape)
    y0, x0 = by * k, bx * k
    y0, x0 = max(0, y0 - 48), max(0, x0 - 48)
    y1, x1 = min(H, y0 + 160), min(W, x0 + 160)
    crop_b = base[y0:y1, x0:x1].astype(np.uint8)
    crop_l = lossy[y0:y1, x0:x1].astype(np.uint8)
    heat = diff[y0:y1, x0:x1]
    axes[r][0].imshow(crop_b); axes[r][0].set_title(f"{p}: baseline", fontsize=11)
    axes[r][1].imshow(crop_l); axes[r][1].set_title(f"{p}: all on (lossy)", fontsize=11)
    im = axes[r][2].imshow(heat, cmap="magma", vmin=0, vmax=max(40, heat.max()))
    axes[r][2].set_title(f"{p}: |diff| (max {int(diff.max())})", fontsize=11)
    for a in axes[r]:
        a.set_xticks([]); a.set_yticks([])
    print(p, "worst block at x=%d y=%d, full-image max diff %d" % (x0, y0, diff.max()))
fig.suptitle("Where the lossy change lands: same seed, zoomed on the worst 64px block", fontsize=13)
fig.tight_layout()
fig.savefig(out, dpi=130)
print("wrote", out)
