"""LinkedIn figure: pre | post | difference for 4 prompts. Usage: python bench/make_prepost_grid.py LOG OUT.png"""
import base64, io, json, pathlib, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

lines = pathlib.Path(sys.argv[1]).read_text().splitlines()
imgs, res = {}, {}
for i, l in enumerate(lines):
  if l.startswith("RESULT "):
    d = json.loads(l[7:]); res[(d["prompt"], d["config"])] = d
  if l.startswith("IMG_BEGIN "):
    _, p, c = l.split(); body = []
    for m in lines[i + 1:]:
      if m.startswith("IMG_END"): break
      body.append(m.strip())
    imgs[(p, c)] = Image.open(io.BytesIO(base64.b64decode("".join(body)))).convert("RGB")
names = [("shopfront", "Bookshop street"), ("poster", "Lisbon poster"), ("fox", "Fox in snow"), ("sign", "Cafe sign")]
fig, axes = plt.subplots(4, 3, figsize=(12, 16.4))
for r, (k, title) in enumerate(names):
  pre, post = imgs[(k, "pre")], imgs[(k, "post")]
  diff = np.abs(np.asarray(pre, np.int16) - np.asarray(post, np.int16)).mean(-1)
  tp, tq = res[(k, "pre")]["median_s"], res[(k, "post")]["median_s"]
  for c, (im, ttl) in enumerate([(pre, "Before  ~4.7 s"), (post, "After  ~2.2 s (2.1x)"), (None, "Difference")]):
    ax = axes[r][c]; ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if im is not None: ax.imshow(im)
    else: ax.imshow(diff, cmap="magma", vmin=0, vmax=60)
    if r == 0 or True: ax.set_title(ttl if r == 0 else "", fontsize=14, fontweight="bold", loc="left")
    if c == 0: ax.set_ylabel(title, fontsize=14, fontweight="bold")
fig.suptitle("Ideogram-4.6-dev inference: same prompt, same seed", fontsize=18, fontweight="bold", x=0.02, ha="left")
fig.text(0.02, 0.005, "RTX PRO 6000 · seed 0 · 1024² · 12 steps · bf16. Text holds; layout and fine detail can shift (lossy). Single seed.", fontsize=11, color="#475569")
fig.tight_layout(rect=(0, 0.015, 1, 0.985)); fig.savefig(sys.argv[2], dpi=110, facecolor="white")
print("wrote", sys.argv[2], {k: res[(k, "pre")]["median_s"] for k, _ in names}, {k: res[(k, "post")]["median_s"] for k, _ in names})
