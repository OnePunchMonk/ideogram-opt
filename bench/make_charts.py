"""Draw benchmark charts from results/ into docs/diagrams/. Usage: python bench/make_charts.py"""
import json, re, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
log = (ROOT / "results/bench_run1_rtxpro6000_log.txt").read_text()
summary = json.loads(log[log.index("{", log.index("SUMMARY_JSON")): log.rindex("}") + 1])
rows = summary["short"]
labels = [k.replace("only_", "").replace("_", " ") for k in rows]
speed = [rows[k]["speedup_vs_baseline"] for k in rows]
diff = [rows[k]["max_pixel_diff_vs_baseline"] for k in rows]
colors = ["#64748b" if d == 0 else "#dc2626" for d in diff]

fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(labels, speed, color=colors)
ax.axvline(1.0, color="#1e3a5f", lw=1, ls="--")
for i, (s, d) in enumerate(zip(speed, diff)):
  ax.text(s + 0.01, i, f"{s:.3f}x  (max diff {d})", va="center", fontsize=9)
ax.set_xlabel("speedup vs baseline (median of 3, RTX PRO 6000, bf16, 1024²)")
ax.set_title("Per-flag speedup. Red = changes the image, grey = identical output")
ax.set_xlim(0, 1.7)
fig.tight_layout()
fig.savefig(ROOT / "docs/diagrams/bench_speedup.png", dpi=150)

fid = (ROOT / "results/fidelity_log.txt").read_text()
fj = json.loads(fid[fid.index("{", fid.index("FIDELITY_JSON")): fid.rindex("}") + 1])
cfgs = ["only_truncate_llm_encode", "only_elide_uniform_attn_mask", "all_on"]
fig, ax = plt.subplots(figsize=(9, 4.5))
w = 0.38
for j, seed in enumerate(["seed0", "seed1"]):
  vals = [fj[seed][c]["frac_pixels_changed"] * 100 for c in cfgs]
  ax.bar([i + (j - 0.5) * w for i in range(len(cfgs))], vals, w, label=seed,
         color=["#93c5fd", "#1e3a5f"][j])
ax.set_xticks(range(len(cfgs)))
ax.set_xticklabels([c.replace("only_", "").replace("_", " ") for c in cfgs])
ax.set_ylabel("% of pixels changed vs baseline")
ax.set_title("Fidelity: lossy flags change 35-60% of pixels (baseline is deterministic)")
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "docs/diagrams/fidelity_pixels_changed.png", dpi=150)
print("charts written")
