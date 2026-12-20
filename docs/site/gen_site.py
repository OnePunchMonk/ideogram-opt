import pathlib
OUT = pathlib.Path(__file__).parent

CSS = """
:root{--ink:#0f172a;--muted:#64748b;--line:#e2e8f0;--red:#b91c1c;--green:#047857;--blue:#1d4ed8;--bg:#f8fafc}
*{box-sizing:border-box}
body{margin:0;font:16px/1.6 -apple-system,system-ui,"Segoe UI",sans-serif;color:var(--ink)}
main{max-width:960px;margin:0 auto;padding:32px 24px 72px}
nav{display:flex;gap:6px;flex-wrap:wrap;border-bottom:1px solid var(--line);padding-bottom:12px;margin-bottom:28px}
nav a{padding:6px 12px;border-radius:999px;color:var(--ink);text-decoration:none;font-size:14px;border:1px solid var(--line)}
nav a.on{background:var(--ink);color:#fff;border-color:var(--ink)}
h1{font-size:30px;line-height:1.2;margin:0 0 8px;letter-spacing:-0.01em}
h2{font-size:20px;margin:40px 0 8px}
h3{font-size:16px;margin:22px 0 6px}
p{margin:0 0 12px}
.sub{color:var(--muted);margin-bottom:24px}
.stats{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}
.stat{border:1px solid var(--line);border-radius:10px;padding:16px}
.stat b{display:block;font-size:28px;letter-spacing:-0.02em}
.stat span{color:var(--muted);font-size:14px}
.cards{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:18px 0}
.card{display:block;border:1px solid var(--line);border-radius:10px;padding:16px;color:var(--ink);text-decoration:none;background:#fff}
.card:hover{border-color:var(--blue)}
.card b{display:block;margin-bottom:4px}
.card span{color:var(--muted);font-size:14px}
table{width:100%;border-collapse:collapse;font-size:15px;margin:8px 0 14px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-size:13px;font-weight:600}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.lossy{color:var(--red);font-weight:600}
.lossless{color:var(--green);font-weight:600}
.note{background:var(--bg);border-left:3px solid var(--blue);padding:12px 16px;border-radius:6px;margin:14px 0}
.warn{background:#fef2f2;border-left:3px solid var(--red)}
figure{margin:16px 0}
figure img{width:100%;border:1px solid var(--line);border-radius:8px;display:block;background:#fff}
figcaption{color:var(--muted);font-size:14px;margin-top:8px}
.read{font-size:15px}
.read li{margin:4px 0}
code{font-size:13px;background:#f1f5f9;padding:1px 5px;border-radius:4px}
footer{color:var(--muted);font-size:13px;margin-top:48px;border-top:1px solid var(--line);padding-top:14px}
a{color:var(--blue)}
.flow{display:flex;flex-direction:column;gap:0;margin:14px 0}
.step{border:1px solid var(--line);border-radius:8px;padding:12px 14px;background:#fff}
.step.q{border-color:var(--blue)}
.step.y{border-color:var(--red);background:#fef2f2}
.step.g{border-color:var(--green);background:#ecfdf5}
.arrow{text-align:center;color:var(--muted);font-size:18px;line-height:1}
@media(max-width:700px){.stats,.cards{grid-template-columns:1fr}}
"""

PAGES = [("index.html", "Overview"), ("quant.html", "Quantitative"), ("qual.html", "Qualitative"), ("diagrams.html", "Diagrams")]

def page(fname, active, title, body):
    nav = "".join(f'<a href="{f}"{" class=on" if f == active else ""}>{lbl}</a>' for f, lbl in PAGES)
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{CSS}</style></head>
<body><main>
<nav>{nav}</nav>
{body}
<footer>Code and logs: <a href="https://github.com/OnePunchMonk/ideogram-opt">github.com/OnePunchMonk/ideogram-opt</a>. Upstream model code: <a href="https://github.com/ideogram-oss/ideogram4.6">ideogram-oss/ideogram4.6</a> (Apache 2.0). Measured on RTX PRO 6000.</footer>
</main></body></html>"""
    (OUT / fname).write_text(html)

# ---------- index ----------
page("index.html", "index.html", "Ideogram-4.6-dev: inference optimisation", """
<h1>Ideogram-4.6-dev: faster inference on an RTX PRO 6000</h1>
<p class="sub">Seven flags, plus four candidates measured on top. Measured on RTX PRO 6000 (HF Jobs). 1024², 12 steps, bf16.</p>
<div class="stats">
  <div class="stat"><b>1.47×</b><span>faster with all seven flags on (4.69 s to 3.19 s)</span></div>
  <div class="stat"><b>2 of 7</b><span>flags change the image; the other five are exact</span></div>
  <div class="stat"><b>61–97%</b><span>of pixels change with all on, on detailed prompts</span></div>
</div>
<div class="note warn"><b>Speed and fidelity trade off.</b> Almost all of the speedup comes from W1 and W4, and both change the output. Layout and text survive; fine detail, edges and colour tone do not. The goal is maximum speed on the RTX PRO 6000, so these flags stay on by default, and the trade-off is measured rather than hidden.</div>
<h2>Before and after</h2>
<figure><img src="diagrams/prepost_4prompts.png" alt="Before and after, four prompts"><figcaption>Same prompt and seed. Before = all flags off (about 4.7 s). After = seven flags, <code>fp8_fused_mlp</code> and <code>compile_transformer</code> (about 2.2 s, 2.1×). Text holds; layout and fine detail can shift. RTX PRO 6000, seed 0, single seed.</figcaption></figure>
<h2>Read by topic</h2>
<div class="cards">
  <a class="card" href="quant.html"><b>Quantitative results</b><span>Per-flag timings, candidates, SDPA, FP8, magic prompt, open items.</span></a>
  <a class="card" href="qual.html"><b>Qualitative results</b><span>Side-by-side images, where the change lands, model artifacts.</span></a>
  <a class="card" href="diagrams.html"><b>Diagrams</b><span>Pipeline, where each flag acts, one transformer step, root-cause reading.</span></a>
  <a class="card" href="https://github.com/OnePunchMonk/ideogram-opt"><b>Repository</b><span>Code, tests, bench scripts and raw logs.</span></a>
</div>
<h2>What is still open</h2>
<ol class="read">
  <li>Make the lossless path faster. Compile and CUDA graphs don't give a lossless speedup yet.</li>
  <li>Decide whether W1 and W4 ship as opt-in or stay default-on.</li>
  <li>Stage A re-run (2026-12-19): compile 1.076×, CUDA graphs 0.993×, <code>fuse_swiglu</code> 1.007×. Fused FP8 SwiGLU now gives 1.21× (1.42× with compile), lossy. Step caching, VAE compile, NVFP4, SageAttention and the AB2 solver were ruled out.</li>
  <li>Peak memory is explained (eager FP8 prep, about 9 GB, now lazy). 38 GB is more than a 32 GB card holds: quantise or offload Qwen3-VL (offloading Qwen3-VL was tried: 4× slower, no fit).</li>
  <li>Test NVFP4 and feature caching, which an external review proposed.</li>
</ol>
""")

# ---------- quantitative ----------
page("quant.html", "quant.html", "Quantitative results", """
<h1>Quantitative results</h1>
<p class="sub">RTX PRO 6000, bf16, 1024², 12 steps. Median of 3 unless stated. Max diff is against the baseline output, so 0 means identical.</p>

<h2>Where the time goes</h2>
<p>Each step runs 34 transformer blocks. The linear layers are about 87% of FLOPs and attention about 13%. The text encoder runs once per prompt.</p>
<table>
  <tr><th>Part</th><th class="n">Cost</th><th>Flag that touches it</th></tr>
  <tr><td>Linear layers (QKV, O, SwiGLU), per step</td><td class="n">75.4 TFLOP, ~87%</td><td>none (candidates only)</td></tr>
  <tr><td>Attention, per step</td><td class="n">11.0 TFLOP, ~13%</td><td>W4, SDPA backend</td></tr>
  <tr><td>Conditioning projection on image slots, per step</td><td class="n">2.06 TFLOP, ~2%</td><td>W2</td></tr>
  <tr><td>Qwen3-VL text encoder, once</td><td class="n">~67 TFLOP, ~6%</td><td>W1</td></tr>
</table>
<p>Profiler: matmul is 68% of CUDA time, flash attention 13%.</p>

<h2>Per-flag timing (short prompt)</h2>
<table>
  <tr><th>Flag</th><th class="n">Median (s)</th><th class="n">Speedup</th><th class="n">Max diff</th><th>Class</th></tr>
  <tr><td>baseline, all off</td><td class="n">4.692</td><td class="n">1.000×</td><td class="n">0</td><td>reference</td></tr>
  <tr><td><code>elide_uniform_attn_mask</code> (W4)</td><td class="n">3.552</td><td class="n">1.326×</td><td class="n">168</td><td class="lossy">changes output</td></tr>
  <tr><td><code>truncate_llm_encode</code> (W1)</td><td class="n">4.412</td><td class="n">1.065×</td><td class="n">169</td><td class="lossy">changes output</td></tr>
  <tr><td><code>precompute_llm_cond</code> (W2)</td><td class="n">4.619</td><td class="n">1.016×</td><td class="n">0</td><td class="lossless">exact</td></tr>
  <tr><td><code>llm_features_param_dtype</code> (W5)</td><td class="n">4.688</td><td class="n">1.001×</td><td class="n">0</td><td class="lossless">exact</td></tr>
  <tr><td><code>precomputed_timesteps</code> (W6)</td><td class="n">4.693</td><td class="n">1.000×</td><td class="n">0</td><td class="lossless">exact</td></tr>
  <tr><td><code>precompute_rotary</code> (W3)</td><td class="n">4.692</td><td class="n">1.000×</td><td class="n">0</td><td class="lossless">exact</td></tr>
  <tr><td><code>inference_mode_call</code> (W7)</td><td class="n">4.705</td><td class="n">0.998×</td><td class="n">0</td><td class="lossless">exact</td></tr>
  <tr><td><b>all seven on</b></td><td class="n"><b>3.186</b></td><td class="n"><b>1.473×</b></td><td class="n">64</td><td>medium prompt: 1.470×, max diff 223</td></tr>
</table>
<figure><img src="diagrams/bench_speedup.png" alt="Speedup per flag"><figcaption>Per-flag speedup from the first benchmark run.</figcaption></figure>

<h2>Candidates measured after the first pass</h2>
<table>
  <tr><th>Candidate</th><th class="n">Median (s)</th><th class="n">Speedup</th><th class="n">Max diff</th><th>Verdict</th></tr>
  <tr><td><code>torch.compile</code></td><td class="n">2.882</td><td class="n">1.096×</td><td class="n">46</td><td class="lossy">changes output</td></tr>
  <tr><td>CUDA graphs</td><td class="n">3.170</td><td class="n">0.996×</td><td class="n">0</td><td class="lossless">exact, no gain</td></tr>
  <tr><td><code>sdpa_backend=flash</code> + elide</td><td class="n">3.501</td><td class="n">1.348×</td><td class="n">168</td><td class="lossy">changes output</td></tr>
  <tr><td><code>fp8_linear</code></td><td class="n">4.737</td><td class="n">0.996×</td><td class="n">175</td><td class="lossy">slower and changes output</td></tr>
</table>
<p class="read">Candidate reference for the first three rows was 3.159 s (compile) and 4.718 s (integrated run).</p>

<h2>Stage A re-run (2026-12-19)</h2>
<p class="read">RTX PRO 6000, 1024², bf16, 12 steps, seed 0 (single seed), median of 3. Reference = the seven original flags.</p>
<table>
  <tr><th>Config</th><th class="n">Time (s)</th><th class="n">Speedup</th><th class="n">Peak GB</th><th class="n">Max diff</th></tr>
  <tr><td>Reference</td><td class="n">3.199</td><td class="n">1.000×</td><td class="n">37.85</td><td class="n">0</td></tr>
  <tr><td><code>compile_transformer</code></td><td class="n">2.974</td><td class="n">1.076×</td><td class="n">37.85</td><td class="lossy">178</td></tr>
  <tr><td><code>cuda_graphs</code></td><td class="n">3.222</td><td class="n">0.993×</td><td class="n">38.34</td><td class="n">0</td></tr>
  <tr><td>compile + graphs</td><td class="n">3.001</td><td class="n">1.066×</td><td class="n">38.83</td><td class="lossy">178</td></tr>
  <tr><td><code>fuse_swiglu</code> (vs 4.717 s baseline)</td><td class="n">4.686</td><td class="n">1.007×</td><td class="n">n/a</td><td class="n">0</td></tr>
</table>
<p class="read">Lazy FP8 preparation explains the old 46.9 vs 38.3 GB peak (about 9 GB). Slicing <code>llm_cond_proj</code> and <code>final_layer</code> gave no measurable speedup. 38 GB is more than a 32 GB card holds.</p>


<h2>Fused FP8 SwiGLU (2026-12-20)</h2>
<p class="read">Same card and setup. Reference = the seven original flags, 3.152 s (short prompt).</p>
<table>
  <tr><th>Config</th><th class="n">Time (s)</th><th class="n">Speedup</th><th class="n">Peak GB</th><th class="n">Pixels changed</th></tr>
  <tr><td><code>fp8_fused_mlp</code></td><td class="n">2.610</td><td class="n">1.208×</td><td class="n">43.62</td><td class="lossy">96.6%</td></tr>
  <tr><td><code>fp8_fused_mlp</code> + compile</td><td class="n">2.225</td><td class="n">1.417×</td><td class="n">43.62</td><td class="lossy">98.0%</td></tr>
</table>
<p class="read">Microbenchmarks: fused FP8 MLP 2.47 ms vs 4.07 ms bf16 per block. VAE compile saves 0.8%; step caching is not viable (residual changes 31–92% between steps); text-encoder offload is 4× slower and does not fit 32 GB.</p>

<figure><img src="diagrams/stage_speedup.png" alt="Stage A and fused FP8 speedups"><figcaption>Speedup vs the seven-flag reference. Red changes the image; grey is identical.</figcaption></figure>

<h2>NVFP4 and SageAttention probes (2026-12-20)</h2>
<table>
  <tr><th>Probe</th><th class="n">Result</th><th>Verdict</th></tr>
  <tr><td>MLP bf16</td><td class="n">4.056 ms</td><td>reference</td></tr>
  <tr><td>MLP NVFP4, eager</td><td class="n">10.93 ms, 24.6% error</td><td>slower than bf16</td></tr>
  <tr><td>MLP NVFP4, compiled</td><td class="n">1.629 ms (2.49×)</td><td class="lossy">error 5× the fused FP8 MLP; not integrated</td></tr>
  <tr><td><code>sageattn</code>, head_dim 256</td><td class="n">refused</td><td>supports only 64, 96, 128</td></tr>
</table>

<h2>Fewer steps and a 2nd-order solver (2026-12-20)</h2>
<table>
  <tr><th>Steps</th><th class="n">Euler (s)</th><th class="n">Speedup</th><th class="n">Euler PSNR (fox / sign)</th><th class="n">AB2 PSNR (fox / sign)</th></tr>
  <tr><td>12</td><td class="n">3.13</td><td class="n">1.00×</td><td class="n">reference</td><td class="n">21.8 / 17.8</td></tr>
  <tr><td>10</td><td class="n">2.64</td><td class="n">1.18×</td><td class="n">20.5 / 19.2</td><td class="n">18.0 / 12.5</td></tr>
  <tr><td>9</td><td class="n">2.40</td><td class="n">1.31×</td><td class="n">18.1 / 17.7</td><td class="n">15.0 / 12.9</td></tr>
  <tr><td>8</td><td class="n">2.15</td><td class="n">1.46×</td><td class="n">15.2 / 17.7</td><td class="n">14.3 / 12.3</td></tr>
</table>
<p class="read">AB2 is worse than Euler at every step count and was removed. Fewer steps changes the layout, not just texture (at 8 steps the fox faces the other way), so it is a speed option that gives a different sample. Seed 0, RTX PRO 6000, single seed, PSNR vs 12-step Euler.</p>

<h2>Training-free layer skipping and repeating (2026-12-20)</h2>
<table>
  <tr><th>Schedule</th><th class="n">Layers</th><th class="n">Speedup</th><th class="n">PSNR fox / text (dB)</th></tr>
  <tr><td>skip 14-20</td><td class="n">28</td><td class="n">1.19×</td><td class="lossy">10.2 / 10.4</td></tr>
  <tr><td>skip 12-22</td><td class="n">24</td><td class="n">1.37×</td><td class="lossy">9.3 / 8.2</td></tr>
  <tr><td>skip 8-26</td><td class="n">16</td><td class="n">2.0×</td><td class="lossy">8.4 / 5.1</td></tr>
  <tr><td>repeat 12-22 ×2</td><td class="n">44</td><td class="n">0.77×</td><td class="n">13.8 / 11.9</td></tr>
</table>
<p class="read">Skipping layers saves time but destroys the image (texture or an unrelated scene). Repeating gives a coherent but different, slower image. Not viable without training. Seed 0, RTX PRO 6000, single seed.</p>

<h2>SDPA kernels at head_dim 256</h2>
<table>
  <tr><th>Backend</th><th class="n">No mask (ms per layer)</th><th class="n">With mask (ms per layer)</th></tr>
  <tr><td>flash</td><td class="n">1.159</td><td class="n">unavailable</td></tr>
  <tr><td>memory-efficient</td><td class="n">3.423</td><td class="n">4.250</td></tr>
  <tr><td>cuDNN</td><td class="n">unavailable</td><td class="n">unavailable</td></tr>
</table>
<p>End-to-end against memory-efficient with the mask kept: removing the mask changes 91% of pixels (max diff 51). cuDNN cannot run in either configuration on this build.</p>

<h2>FP8 GEMM vs end-to-end</h2>
<table>
  <tr><th>Test</th><th class="n">bf16</th><th class="n">FP8 rowwise</th><th class="n">Speedup</th></tr>
  <tr><td>GEMM, 4196 × 4608 × 12288 (median of 20)</td><td class="n">1.177 ms</td><td class="n">0.658 ms</td><td class="n">1.79×</td></tr>
  <tr><td>Full model, short prompt</td><td class="n">4.692 s</td><td class="n">4.737 s</td><td class="n">0.996×</td></tr>
</table>
<p>The GEMM is faster but the full model is not. The likely cause is the per-call cast and scaling. This is an inference, not measured.</p>

<h2>Magic prompt (Gemini Flash via OpenRouter)</h2>
<p>16 calls over 8 detailed prompts: median 5.37 s, range 4.44–7.83 s. This is latency for a text rewrite, not GPU time.</p>

<h2>Main-branch check</h2>
<table>
  <tr><th>Check</th><th>Result</th></tr>
  <tr><td>Defaults, all flags off (short)</td><td>4.689 s, reproduces 4.692 s</td></tr>
  <tr><td>All on including FP8 (short)</td><td>3.202 s, max diff 189. Not comparable with 3.186 s, because FP8 is included.</td></tr>
  <tr><td>Peak memory, baseline</td><td>46.9 GB on main vs 38.3 GB earlier. Explained: FP8 weights were prepared at load (about 9 GB). Now lazy; baseline peak is 38.2 GB.</td></tr>
  <tr><td>SDPA on main</td><td>Availability and per-layer tables match the table above.</td></tr>
</table>
<p class="note">Resolved in the 2026-12-19 re-run: all seven flags without FP8 give 3.183 s (short) and 3.213 s (medium), matching 3.186 s. Fewer steps and a 2nd-order solver were measured: steps scale linearly, AB2 is worse than Euler. Training-free layer skipping breaks the image.</p>
""")

# ---------- qualitative ----------
page("qual.html", "qual.html", "Qualitative results", """
<h1>Qualitative results</h1>
<p class="sub">Same seed, same prompt. Baseline (all flags off) next to each config. Images are 768 px copies of the full 1024² output.</p>

<h2>What holds</h2>
<ul class="read">
  <li>Layout, main subjects and lettering survive every lossy config on every prompt.</li>
  <li>The five exact flags give identical images (max diff 0) on all eight detailed prompts.</li>
</ul>

<h2>What changes</h2>
<ul class="read">
  <li>Fine detail, edges and colour tone shift across the whole image. The change is not in one place.</li>
  <li>Short prompts: the two lossy flags change 35–60% of pixels. Detailed prompts: all on changes 61–97%.</li>
  <li>PSNR overstates the change on flat-colour art. The poster reads 17.6 dB but looks close to baseline.</li>
</ul>

<h2>Detailed prompts: baseline, W1, W4, all on</h2>
<figure><img src="diagrams/eval_grid_1.png" alt="Detailed prompts, part 1"><figcaption>Shopfront, recipe card, poster, mountain scene.</figcaption></figure>
<figure><img src="diagrams/eval_grid_2.png" alt="Detailed prompts, part 2"><figcaption>Product label, crowd, menu board, interior.</figcaption></figure>

<h2>Fused FP8: reference vs fp8_fused_mlp vs + compile</h2>
<figure><img src="diagrams/qualitative_fp8_fused.png" alt="Fused FP8 qualitative grid"><figcaption>Seed 0, RTX PRO 6000, 1024². Composition and the sign text hold; fine texture differs. Single seed, two prompts.</figcaption></figure>

<h2>Fewer steps and AB2 vs 12-step Euler</h2>
<figure><img src="diagrams/qualitative_solver.png" alt="Solver and step count grid"><figcaption>Seed 0, RTX PRO 6000, 1024². Fewer steps changes the scene; the sign text stays legible.</figcaption></figure>

<h2>Layer skipping and repeating vs full 34 layers</h2>
<figure><img src="diagrams/qualitative_layer_schedule.png" alt="Layer schedule grid"><figcaption>Seed 0, RTX PRO 6000, 1024². Skipping layers breaks the image; repeating gives a different one.</figcaption></figure>

<h2>Where the change lands</h2>
<figure><img src="diagrams/lossy_crops.png" alt="Worst block crops"><figcaption>Zoomed worst 64 px block for two prompts, with absolute difference. The fox treeline shifts; the shopfront door frame and cornice shift; the sign text does not.</figcaption></figure>

<h2>Earlier short-prompt comparison</h2>
<figure><img src="diagrams/qualitative_grid.png" alt="Fox and sign prompts"><figcaption>Fox and sign prompts, seed 0. Composition and text survive every lossy config.</figcaption></figure>

<h2>Model artifacts (also in baseline)</h2>
<div class="note">
<ul class="read">
  <li>The chalkboard sign in the shopfront prompt is illegible in every config, baseline included.</li>
  <li>The poster's checkerboard background is in baseline too. It comes from the model, not from the flags.</li>
</ul>
</div>

<h2>Fidelity numbers</h2>
<figure><img src="diagrams/fidelity_pixels_changed.png" alt="Pixels changed by config"><figcaption>Share of pixels changed against baseline, seeds 0 and 1, short prompts.</figcaption></figure>
""")

# ---------- diagrams ----------
page("diagrams.html", "diagrams.html", "Diagrams", """
<h1>Diagrams</h1>
<p class="sub">Each diagram, what to look for, and what it does not show.</p>

<h2>1. Dataflow: one generation</h2>
<figure><img src="diagrams/ideogram_dataflow.png" alt="Dataflow"></figure>
<p class="read"><b>Read it as:</b> the prompt goes through Qwen3-VL-8B once, and its 13 hidden-state taps become conditioning for the DiT. The DiT then runs 12 denoising steps on a packed sequence (text, reference, output image tokens). A conv VAE decodes the latent to pixels.</p>
<p class="read"><b>Not shown:</b> the magic-prompt rewrite, which is an optional external call before this pipeline.</p>

<h2>2. Where each flag acts</h2>
<figure><img src="diagrams/ideogram_optimisation_map.png" alt="Optimisation map"></figure>
<p class="read"><b>Read it as:</b> green flags are exact, red flags change the output. The dashed box is the 12-step loop, where most of the time goes. Only the text encoder (W1, W2, W5) and attention (W4) are touched by a flag. The linear layers (about 87% of FLOPs) are only touched by `fp8_linear`, which changes the output and is slower on this card. That is why the exact speedup is small.</p>

<h2>3. One transformer step</h2>
<figure><img src="diagrams/transformer_step.png" alt="Transformer step"></figure>
<p class="read"><b>Read it as:</b> one call to the DiT with its tensor shapes. The per-step work repeated every call (conditioning projection, rotary tables, timestep) is what W2, W3 and W6 remove. The attention mask (red) is what W4 removes for a single sample.</p>

<h2>4. Root cause of the lossy difference</h2>
<p class="read">The question was whether W1 and W4 are bugs or numerical differences. Each step below was tested on the GPU.</p>
<div class="flow">
  <div class="step q"><b>Does W4 change the output when the SDPA backend is held fixed?</b><br>Forcing the same backend on both sides gives max diff 0 on three prompts.</div>
  <div class="arrow">↓ no, so the change comes from the kernel choice</div>
  <div class="step g"><b>W4 is a kernel difference, not a logic change.</b> Flash without a mask runs a different kernel from memory-efficient attention with a mask.</div>
  <div class="arrow">&nbsp;</div>
  <div class="step q"><b>Does W1 change the output when the backend is held fixed?</b><br>Yes: 63–93% of pixels change with the backend fixed.</div>
  <div class="arrow">↓ so we measured the feature difference directly</div>
  <div class="step q"><b>How big is the W1 feature difference?</b><br>Max 0.12% of the largest text feature, about one bf16 rounding step.</div>
  <div class="arrow">↓ it is rounding, not a bug</div>
  <div class="step y"><b>The sampler amplifies bf16-level differences.</b> Adding bf16-scale noise to the text features changes 62–93% of pixels too.</div>
</div>
<p class="read"><b>Not shown:</b> whether a different sampler precision would remove the amplification. Not tested.</p>

<h2>5. Decision</h2>
<div class="note">Ship W1 and W4 as opt-in, or keep them default-on, depending on how much visible change is acceptable. The numbers are in the quantitative and qualitative pages. The choice is still open.</div>
""")
print("pages written:", [p for p, _ in PAGES])
