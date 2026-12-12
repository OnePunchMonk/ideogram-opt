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

Lossless-only is exact (max diff 0) on all eight prompts. Lettering and layout survive the lossy configs on shopfront, recipe card and poster (`docs/diagrams/eval_text_grid.png`). The chalkboard sign is illegible in every config, baseline included. The poster checkerboard background also appears in baseline, so it is a model artifact. PSNR overstates the change on flat-colour art.
