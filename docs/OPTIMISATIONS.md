# Optimisations: qualitative and quantitative

## Quantitative model (from the config, B=1, 1024², 100-token prompt)
Derived in `docs/architecture.md` §6. Image tokens = 4,096 (patch 2, 16 px per token).
L = cond_len + 4,096 ≈ 4,196.

| Quantity | Value |
|---|---|
| Transformer parameters | 9.28 B (card: 9.3 B) |
| Block linear FLOPs per step | 75.4 TFLOP |
| Attention FLOPs per step | 11.0 TFLOP (12.8% of step) |
| llm_cond_proj FLOPs per step (wasted on image slots) | 2.06 TFLOP |
| 12-step transformer total | ~1,060 TFLOP |
| Qwen3-VL over full packed length (once) | ~67 TFLOP (~6% of total) |
| Qwen3-VL over text only (100 tokens) | ~1.6 TFLOP |

Predicted FLOP savings, before measuring:
- W1 removes ~65 TFLOP of ~1,130 total, about 6%.
- W2 removes 2.06 TFLOP × 11 steps ≈ 23 TFLOP, about 2%.
- W3 is negligible in FLOPs.
- W4 removes no FLOPs. Its gain comes from the faster flash-attention kernel, which
  is a kernel-choice effect, not a FLOP reduction.

## Measured: RTX PRO 6000, bf16, 1024², 12 steps (run 1, prompt "short", median of 3)
| Config | Median s | Speedup | Peak GB | Max pixel diff |
|---|---|---|---|---|
| baseline (all off) | 4.69 | 1.00× | 38.2 | 0 |
| truncate_llm_encode only | 4.41 | 1.06× | 38.2 | 169 |
| precompute_llm_cond only | 4.62 | 1.02× | 38.7 | 0 |
| precompute_rotary only | 4.69 | 1.00× | 38.2 | 0 |
| elide_uniform_attn_mask only | 3.54 | 1.33× | 38.2 | 168 |
| llm_features_param_dtype only | 4.68 | 1.00× | 37.8 | 0 |
| precomputed_timesteps only | 4.69 | 1.00× | 38.2 | 0 |
| inference_mode_call only | 4.70 | 1.00× | 38.2 | 0 |
| all on | 3.19 | 1.47× | 38.3 | 64 |

Medium prompt (run 1): all on 1.47×, max pixel diff 223.

Profiler (all on, short prompt): the largest GPU share is matrix multiplies (`aten::mm`, 68%),
with the top CUDA kernels being sm_120 MMA tiles and flash attention (13%).
Full tables: `results/bench_run1_rtxpro6000_log.txt`.

## Qualitative per-flag assessment
| Flag | What it changes | Class | Why | Status |
|---|---|---|---|---|
| truncate_llm_encode (W1) | Qwen3-VL runs only over the conditioning prefix | Lossy on GPU (35–60% pixels changed, PSNR 37–41) | Exact in theory on CPU (3e-8). The GPU change is larger than rounding and its cause is not yet isolated. | Measured, lossy, default off pending root cause |
| precompute_llm_cond (W2) | Conditioning projection computed once | Lossless (0 diff) | Same ops, reused result | Measured, lossless |
| precompute_rotary (W3) | RoPE tables computed once | Lossless (0 diff) | Same tensors, reused | Measured, lossless |
| elide_uniform_attn_mask (W4) | attn_mask=None for one sample | Lossy on GPU (40–60% pixels changed, PSNR 37–41) | Likely a different SDPA kernel (flash), but not verified | Measured, lossy, default off pending root cause |
| llm_features_param_dtype (W5) | Cast LLM features once | Lossless | Same cast, done once | Measured, lossless, no speed gain |
| precomputed_timesteps (W6) | Schedule computed once | Lossless | Same values | Measured, lossless, no speed gain |
| inference_mode_call (W7) | inference_mode instead of no_grad | Lossless | Same math | Measured, lossless, no speed gain |

## Fidelity (RTX PRO 6000, bf16, 1024², 12 steps, prompt "short", seeds 0 and 1)
Reference: baseline run 1. Full JSON in `results/fidelity_log.txt`.

| Seed | Config | Max abs | Mean abs | PSNR dB | Pixels changed |
|---|---|---|---|---|---|
| 0 | baseline run 2 | 0 | 0 | inf | 0% |
| 0 | only truncate_llm_encode | 169 | 1.20 | 37.0 | 61.6% |
| 0 | only elide_uniform_attn_mask | 168 | 0.83 | 37.8 | 40.0% |
| 0 | all on | 64 | 0.69 | 41.7 | 35.2% |
| 1 | only truncate_llm_encode | 162 | 0.88 | 40.7 | 53.6% |
| 1 | only elide_uniform_attn_mask | 182 | 0.98 | 40.5 | 59.6% |
| 1 | all on | 169 | 0.84 | 40.5 | 60.2% |

Findings:
- The baseline is deterministic: run 1 and run 2 are identical. So the lossy differences are caused by the flags, not by run-to-run noise.
- Both lossy flags change a large share of pixels (35–60%), not just a few. That is not rounding noise.
- PSNR of 37–42 dB is visible on close inspection. Both lossy flags are off by default in the repo until they are fixed or accepted explicitly.

## Not yet done
- `torch.compile` on the transformer blocks: estimated by one review as 4–5% but unverified.
- VAE decoder timing: not measured.
- Magic prompt and snapback timing: not in the benchmark.
- Root cause of the lossy differences (kernel change vs. a logic bug).


## Detailed-prompt eval (RTX PRO 6000, bf16, 1024², seed 0)

Eight 60–100 word prompts, baseline vs each config. Job `6b1d3c2283f78225c4a12403`, log in `results/eval_detailed_log.txt`.

| Prompt | Truncate PSNR dB | Elide PSNR dB | All-on PSNR dB | All-on pixels changed % |
|---|---:|---:|---:|---:|
| shopfront | 21.1 | 23.1 | 23.9 | 95.5 |
| recipe_card | 27.6 | 27.2 | 28.4 | 90.2 |
| mountain_scene | 36.2 | 35.8 | 37.7 | 73.8 |
| poster_text | 17.7 | 17.5 | 17.6 | 69.6 |
| product_label | 35.7 | 35.8 | 36.3 | 61.3 |
| crowd_detail | 23.1 | 23.9 | 25.7 | 93.9 |
| menu_board | 19.9 | 22.6 | 22.2 | 96.5 |
| interior_detail | 25.1 | 25.4 | 25.3 | 96.6 |

Lossless-only is exact (max diff 0) on all eight prompts. Lettering and layout survive the lossy configs on every prompt (`docs/diagrams/eval_grid_1.png`, `eval_grid_2.png`). The chalkboard sign is illegible in every config, baseline included. The poster checkerboard background also appears in baseline, so it is a model artifact. PSNR overstates the change on flat-colour art.

## Root-cause probe (RTX PRO 6000, bf16, 1024², seed 0)

Job `6b1d47f2cc12545d656586a9`, log in `results/root_cause_log.txt`. Probe script: `bench/probe_root_cause.py`.

"math" means the SDPA math backend is forced on both sides of the comparison.

| Compare | Prompt | Max diff | Pixels changed % |
|---|---|---:|---:|
| elide_math vs baseline_math | fox | 0 | 0.0 |
| elide_math vs baseline_math | shopfront | 0 | 0.0 |
| elide_math vs baseline_math | poster_text | 0 | 0.0 |
| truncate_math vs baseline_math | fox | 178 | 83.6 |
| truncate_math vs baseline_math | shopfront | 219 | 93.4 |
| truncate_math vs baseline_math | poster_text | 241 | 63.4 |
| baseline_math vs baseline (default backend) | fox | 94 | 73.5 |
| baseline_math vs baseline (default backend) | shopfront | 219 | 92.5 |
| baseline_math vs baseline (default backend) | poster_text | 235 | 68.5 |
| baseline_noise vs baseline (bf16-scale noise on text features) | fox | 54 | 61.5 |
| baseline_noise vs baseline (bf16-scale noise on text features) | shopfront | 229 | 92.9 |
| baseline_noise vs baseline (bf16-scale noise on text features) | poster_text | 235 | 65.2 |

VAE decode at 1024²: 0.088 s median (5 runs), about 3% of the 3.19 s all-on run.

Interpretation:
- **W4 (elide_uniform_attn_mask):** the mask logic is exact. Its difference from baseline comes entirely from the SDPA kernel choice (flash without a mask vs the masked kernel). Forcing the same backend removes the difference.
- **W1 (truncate_llm_encode):** not a backend effect. Under the same forced backend it still changes 63–93% of pixels. The feature difference has not been measured directly, so whether truncation is exact at the feature level is still open.
- **Sensitivity:** bf16-scale noise on the text features, or a backend switch alone, changes pixels by the same order as W1. The sampler is sensitive to bf16-level perturbations, so W1 and W4 are numerical differences, not visible bugs.

## Compile and CUDA graphs (RTX PRO 6000, bf16, 1024², 12 steps, seed 0)

Job `6b1d4e1bcc12545d6565985c`, log `results/compile_graphs_log.txt`. Script `bench/bench_compile_graphs.py`. Written by Mistral Vibe on branch `opt/compile-graphs`.

| Config | Median (s) | Speedup vs reference | Max pixel diff |
|---|---:|---:|---:|
| reference (flags off) | 3.159 | 1.000× | 0 |
| `torch.compile` | 2.882 | 1.096× | 46 |
| CUDA graphs | 3.170 | 0.996× | 0 |
| compile + CUDA graphs | 2.883 | 1.095× | 46 |

`torch.compile` changes the output (max diff 46), so it fails the lossless bar. CUDA graphs are exact but give no speedup.

## SDPA backends at head_dim 256 (RTX PRO 6000, bf16)

Job `6b1d586bcc12545d6565aeda`, log `results/sdpa_backend_log.txt`. Script `bench/bench_sdpa_backend.py`. Written by Cursor, fixed by Mistral Vibe on branch `opt/sdpa-cudnn`.

Availability:

| Backend | No mask (batch 1) | With block mask |
|---|---|---|
| flash | ok | unavailable |
| memory-efficient | ok | ok |
| cuDNN | unavailable | unavailable |

Per-layer attention time, median of 5 (ms):

| Backend | No mask | With mask |
|---|---:|---:|
| flash | 1.159 | unavailable |
| memory-efficient | 3.441 | 4.246 |
| cuDNN | unavailable | unavailable |

The run ended before the end-to-end A/B section. That section forces cuDNN and flash, which raises when the mask is present. The end-to-end pixel diff for the SDPA flag is therefore not measured. Flash without a mask is about 3× faster per layer than memory-efficient, which is the same effect `elide_uniform_attn_mask` exploits.

## SDPA end-to-end A/B (RTX PRO 6000, bf16, 1024², 12 steps, seed 0, "fox" prompt)

Job `6b1d5e6783f78225c4a17a3f`, log `results/sdpa_backend_log.txt`, script `bench/bench_sdpa_backend.py`. Reference: memory-efficient attention pinned with the mask kept. This reference differs from the default-dispatch baseline used in the fidelity tables above, so the numbers are not directly comparable to those.

| Config | Max pixel diff vs reference | Pixels changed % |
|---|---:|---:|
| Reference (mem-efficient, mask kept) | 0 | 0 |
| `elide_uniform_attn_mask` alone (flash, mask removed) | 51 | 91.3 |
| `sdpa_backend=flash` + elide | 51 | 91.3 |
| `sdpa_backend=cudnn` + elide | unavailable: no available kernel | — |
| `sdpa_backend=cudnn`, mask kept | unavailable: no available kernel | — |

`sdpa_backend=flash` and `elide_uniform_attn_mask` alone give identical output, as expected, since both run flash without a mask. cuDNN does not run at head_dim 256 on this build.

## FP8 linears (RTX PRO 6000, bf16 vs FP8, 1024², 12 steps, CFG-free)

Flag `fp8_linear` (default off). Rowwise dynamic W8A8 via `torch._scaled_mm` for QKV, O and SwiGLU linears. AdaLN, norms, patch projections, final layers and `llm_cond_proj` stay bf16. Written by Codex, branch `opt/fp8-linear`.

| Prompt | Seed | Max diff | Mean diff | PSNR (dB) |
|---|---:|---:|---:|---:|
| fox | 0 | 175 | 3.65 | 28.3 |
| fox | 1 | 195 | 9.77 | 23.3 |
| market | 0 | 225 | 11.92 | 20.6 |
| market | 1 | 210 | 15.47 | 18.7 |
| poster | 0 | 226 | 8.30 | 19.3 |
| poster | 1 | 216 | 7.77 | 20.5 |

Median time: 4.705 s baseline, 4.765 s FP8, so 0.987×. FP8 is slower and changes the output more than W1 or W4, so it stays off.

## Integrated branch, W1 feature check, FP8 GEMM, magic prompt (RTX PRO 6000, bf16, 1024², seed 0)

Job `6b1d6db383f78225c4a185d7`, log `results/gpu_round_log.txt`, script `bench/gpu_round.py`. Integrated code is branch `integrate-opts`.

**W1 feature-level check.** Text features at the 19 LLM positions, full run vs truncated run:

| Quantity | Value |
|---|---:|
| Max abs difference | 16.0 |
| Mean abs difference | 0.035 |
| Largest feature magnitude | 13,824 |
| Max difference relative to largest feature | 0.12% |

That is about one bf16 rounding step relative to the largest feature. Truncation is equivalent up to bf16 rounding, so W1 does not look like a logic error. The sampler then amplifies that rounding into the visible pixel changes seen in the tables above.

**Integrated flags, against the reference (4.718 s):**

| Config | Median (s) | Speedup | Max diff | Pixels changed % |
|---|---:|---:|---:|---:|
| reference | 4.718 | 1.000× | 0 | 0 |
| `compile_transformer` | 4.336 | 1.088× | 156 | 97.8 |
| `cuda_graphs` | 4.677 | 1.009× | 0 | 0 |
| `sdpa_backend=flash` + elide | 3.501 | 1.348× | 168 | 66.6 |
| `fp8_linear` | 4.737 | 0.996× | 175 | 98.9 |

**FP8 GEMM microbenchmark**, shape 4196 × 4608 × 12288 (median of 20):

| Kernel | Time (ms) | Speedup |
|---|---:|---:|
| bf16 | 1.177 | 1.000× |
| FP8 rowwise (`torch._scaled_mm`) | 0.658 | 1.789× |

The GEMM alone is 1.8× faster in FP8, but the end-to-end FP8 run is not faster. The likely cause is the per-call activation cast and scaling, which the microbenchmark leaves out. This is an inference, not measured.

**Magic prompt (Gemini Flash via OpenRouter), 16 calls over 8 detailed prompts:** median 5.37 s, range 4.44 to 7.83 s. Results in `results/magic_prompt_timing.json`.
