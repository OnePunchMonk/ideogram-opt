"""Chart for the Stage A / fused FP8 re-runs. Usage: python bench/make_stage_charts.py"""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
cg = {}
for line in (ROOT / "results/stageA_compile_graphs_rtxpro6000_log.txt").read_text().splitlines():
  if line.startswith('{"') and '"median_s"' in line and "per_step_s" in line:
    cg.update(json.loads(line))
fp8 = {}
for line in (ROOT / "results/fp8_fused_rtxpro6000_log.txt").read_text().splitlines():
  if line.startswith("RESULT "):
    d = json.loads(line[7:])
    if d["prompt"] == "short":
      fp8[d["config"]] = d
ref_cg, ref_fp8 = cg["reference"]["median_s"], fp8["reference"]["median_s"]
rows = [
  ("compile", ref_cg / cg["compile"]["median_s"], cg["compile"]["max_pixel_diff_vs_reference"]),
  ("cuda graphs", ref_cg / cg["graphs"]["median_s"], 0),
  ("compile + graphs", ref_cg / cg["compile_graphs"]["median_s"], cg["compile_graphs"]["max_pixel_diff_vs_reference"]),
  ("fp8_fused_mlp", ref_fp8 / fp8["fp8_fused_mlp"]["median_s"], fp8["fp8_fused_mlp"]["max_pixel_diff"]),
  ("fp8_fused_mlp + compile", ref_fp8 / fp8["fp8_fused_mlp+compile"]["median_s"], fp8["fp8_fused_mlp+compile"]["max_pixel_diff"]),
]
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=["#64748b" if r[2] == 0 else "#dc2626" for r in rows])
ax.axvline(1.0, color="#1e3a5f", lw=1, ls="--")
for i, r in enumerate(rows):
  ax.text(r[1] + 0.01, i, f"{r[1]:.3f}x  (max diff {r[2]})", va="center", fontsize=9)
ax.set_xlim(0, 1.7); ax.invert_yaxis()
ax.set_xlabel("speedup vs the seven-flag reference (median of 3, RTX PRO 6000, bf16, 1024², seed 0)")
ax.set_title("Stage A and fused FP8. Red = changes the image, grey = identical output")
fig.tight_layout(); fig.savefig(ROOT / "docs/diagrams/stage_speedup.png", dpi=150)
print("wrote docs/diagrams/stage_speedup.png")
