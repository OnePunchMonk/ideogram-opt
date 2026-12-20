# Quantitative results

Hardware: NVIDIA RTX PRO 6000 (Blackwell, sm_120, 96 GB) on HF Jobs.
Settings: bf16, 1024×1024, 12 steps, CFG-free, median of 3 runs unless stated.

## 1. Where the FLOPs are

Derived from `docs/architecture.md` §6. Image tokens 4,096 (patch 2, 16 px per token), packed length L ≈ 4,196.

| Quantity | Per step | Share |
|---|---:|---:|
| Block linear layers (QKV, O, SwiGLU) | 75.4 TFLOP | ~87% |
| Attention | 11.0 TFLOP | ~13% |
| `llm_cond_proj` on image slots (wasted) | 2.06 TFLOP | ~2% |

Qwen3-VL runs once per prompt: ~67 TFLOP over the full packed length (~6% of total), ~1.6 TFLOP over the 100 text tokens only.

Profiler (all flags on, short prompt): matmul (`aten::mm`) 68% of CUDA time, flash attention 13%.

## 2. Per-flag timing (short prompt)

| Flag | Median (s) | Speedup | Peak GB | Max pixel diff vs baseline |
|---|---:|---:|---:|---:|
| baseline (all off) | 4.692 | 1.000× | 38.2 | 0 |
| `truncate_llm_encode` (W1) | 4.412 | 1.065× | 38.2 | 169 |
| `precompute_llm_cond` (W2) | 4.619 | 1.016× | 38.7 | 0 |
| `precompute_rotary` (W3) | 4.692 | 1.000× | 38.2 | 0 |
| `elide_uniform_attn_mask` (W4) | 3.552 | 1.326× | 38.2 | 168 |
| `llm_features_param_dtype` (W5) | 4.688 | 1.001× | 37.8 | 0 |
| `precomputed_timesteps` (W6) | 4.693 | 1.000× | 38.2 | 0 |
| `inference_mode_call` (W7) | 4.705 | 0.998× | 38.2 | 0 |
| all seven on | 3.186 | 1.473× | 38.3 | 64 |

Medium prompt: all on 1.470×, max diff 223.

Note: the main-branch re-run (below) measured the same baseline (4.689 s), but its "all on" also included `fp8_linear`, so it is not comparable with the 3.186 s row.

## 3. Candidates measured after the first pass (short prompt unless stated)

| Candidate | Median (s) | Speedup | Max diff | Notes |
|---|---:|---:|---:|---|
| `torch.compile` | 2.882 | 1.096× | 46 | changes output; reference here 3.159 s |
| CUDA graphs | 3.170 | 0.996× | 0 | exact, no gain |
| `sdpa_backend=flash` + elide | 3.501 | 1.348× | 168 | integrated run, reference 4.718 s |
| `fp8_linear` | 4.737 | 0.996× | 175 | slower, changes output |

SDPA backends at head_dim 256:

| Backend | No mask (ms per layer) | With mask (ms per layer) |
|---|---:|---:|
| flash | 1.159 | unavailable |
| memory-efficient | 3.423 | 4.250 |
| cuDNN | unavailable | unavailable |

FP8 GEMM microbenchmark, 4196 × 4608 × 12288 (median of 20): bf16 1.177 ms, FP8 rowwise 0.658 ms (1.79×). The end-to-end FP8 run is not faster; the likely cause is the per-call cast and scaling, not measured.

## 4. Magic prompt (Gemini Flash via OpenRouter)

16 calls over 8 detailed prompts: median 5.37 s, range 4.44–7.83 s. Raw data: `results/magic_prompt_timing.json`.

## 5. Main-branch check

| Check | Result |
|---|---|
| Baseline, all off (short) | 4.689 s, reproduces 4.692 s |
| All on including FP8 (short) | 3.202 s, max diff 189 |
| Peak memory baseline | 46.9 GB on main vs 38.3 GB earlier. Explained in section 7: FP8 weights were prepared at load time. |

SDPA on main reproduces the availability and per-layer tables above.

## 6. Open


## 7. Stage A re-run (2026-12-19)

Hardware: RTX PRO 6000 (96 GB), HF Jobs. 1024², bf16, 12 steps, seed 0 (single seed), median of 3. Raw logs: `results/stageA_bench_rtxpro6000_log.txt`, `results/stageA_compile_graphs_rtxpro6000_log.txt`.

Code changes in this round: FP8 weights prepared lazily (first `fp8_linear=True` call, not at load); `llm_cond_proj` computed on LLM-token rows only; `final_layer` run on image tokens only (`output_start`); new flags `fuse_swiglu` and `offload_text_encoder`. The first three are always on, so "baseline all off" here includes them.

| Config (short prompt) | Time (s) | Peak GB | Max pixel diff |
|---|---:|---:|---:|
| Baseline, all off | 4.717 | 38.23 | 0 |
| `fuse_swiglu` only | 4.686 | 46.92* | 0 |
| `fp8_linear` only | 4.769 | 46.92 | 174 |
| All on (incl. FP8) | 3.183 | 46.53* | 183 |
| All on, medium prompt | 3.213 | 46.53* | n/a |

*FP8 buffers from an earlier config stay allocated, so later peaks include them.

| Compile and graphs (reference = seven original flags) | Time (s) | Speedup | Peak GB | Max diff |
|---|---:|---:|---:|---:|
| Reference | 3.199 | 1.000× | 37.85 | 0 |
| `compile_transformer` | 2.974 | 1.076× | 37.85 | 178 |
| `cuda_graphs` | 3.222 | 0.993× | 38.34 | 0 |
| Compile + graphs | 3.001 | 1.066× | 38.83 | 178 |

Findings:

- The 46.9 vs 38.3 GB peak was the eager FP8 prepare at load (about 9 GB). With the lazy prepare the baseline peak is 38.23 GB.
- Slicing `llm_cond_proj` and `final_layer`: no measurable speedup (all on 3.183 s vs 3.186 s before). Within noise.
- `fuse_swiglu`: 1.007×, pixel diff 0 in this run. The GEMMs are compute bound, so one wider GEMM gains little.
- `cuda_graphs` stays at no gain: the step is GPU bound, not launch bound.
- `compile_transformer` gives 1.076× here, 1.096× earlier, and changes output.
- 38 GB peak is more than a 32 GB card holds. `offload_text_encoder` was tried and removed (section 8).

## 8. Fused FP8 SwiGLU and ceiling microbenchmarks (2026-12-20)

Hardware: RTX PRO 6000 (96 GB), HF Jobs. 1024², bf16, 12 steps, seed 0 (single seed), median of 3. Logs: `results/fp8_fused_rtxpro6000_log.txt`, `results/micro_ceilings_rtxpro6000_log.txt`.

New flag `fp8_fused_mlp`: one fused quantise plus one `w13` GEMM, then one quantise plus one `w2` GEMM, fast accumulation. Lossy.

| Config | Time (s) | Speedup | Peak GB | Max diff | Pixels changed |
|---|---:|---:|---:|---:|---:|
| Reference (seven flags), short | 3.152 | 1.000× | 37.84 | 0 | 0% |
| `fp8_fused_mlp`, short | 2.610 | 1.208× | 43.62 | 202 | 96.6% |
| `fp8_fused_mlp` + compile, short | 2.225 | 1.417× | 43.62 | 193 | 98.0% |
| Reference, medium | 3.173 | 1.000× | 43.63* | 0 | 0% |
| `fp8_fused_mlp`, medium | 2.627 | 1.208× | 43.63 | 225 | 98.6% |
| `fp8_fused_mlp` + compile, medium | 2.232 | 1.422× | 43.63 | 225 | 98.4% |

*Peak includes FP8 buffers left from the earlier config. Peak rises about 5.8 GB because the fused FP8 weights sit next to the bf16 ones.

Ceiling microbenchmarks (one block, 4196 tokens):

| Item | Result | Verdict |
|---|---|---|
| MLP, bf16 vs current FP8 vs fused FP8 | 4.073 ms, 4.343 ms, 2.473 ms (fast accum) | fused FP8 is 1.65× on the MLP; built into `fp8_fused_mlp`. Rel. error 4.7% per MLP |
| SDPA flash at head_dim 256 | 1.134 ms | `sageattention` is not installed; not measured |
| VAE decode, eager vs channels_last + compile | 84.7 ms vs 60.1 ms (max diff 0.039) | saves 25 ms of 3.2 s (0.8%); not worth it |
| Step caching: relative change of the layer 1-33 residual between steps | 0.31–0.92 | too large to reuse; not pursued |
| `offload_text_encoder` | 13.95 s vs 3.19 s, peak 38.23 vs 39.56 GB | 4× slower and no fit on 32 GB, because the DiT is resident during the encode. Removed |

Not done: NVFP4, a 2nd-order solver, `sageattention`/FA3. They need new dependencies or a visual quality check and are not measured.

## 9. NVFP4 and SageAttention probes (2026-12-20)

Hardware: RTX PRO 6000 (96 GB), HF Jobs, one MLP block at 4196 tokens, torchao 0.18.0. Log: `results/micro_fp4_sage_rtxpro6000_log.txt`.

| Probe | Result | Verdict |
|---|---|---|
| MLP bf16 | 4.056 ms | reference |
| MLP NVFP4 (torchao, eager) | 10.932 ms, rel. error 24.6% | slower than bf16 |
| MLP NVFP4 (torchao, compiled) | 1.629 ms (2.49×) | fast, but the error is 5× the fused FP8 MLP (4.7%) |
| MLP NVFP4, triton kernel | not run: needs `mslk` | |
| SDPA flash, head_dim 256 | 1.125 ms | reference |
| `sageattn`, head_dim 256 | refused: head_dim must be 64, 96 or 128 | cannot run on this model |

NVFP4 is not integrated: a 24.6% per-MLP error would compound over 34 blocks and 12 steps, and it needs `torchao` plus a low-rank correction (SVDQuant style) to be usable. `sageattention` cannot run at head_dim 256, so attention stays on flash.

Raw logs: `results/`.

## 10. Fewer steps and a 2nd-order solver (2026-12-20)

Hardware: RTX PRO 6000 (96 GB), HF Jobs. 1024², bf16, seed 0 (single seed), median of 3. PSNR is against the 12-step Euler image of the same prompt. Log: `results/solver_rtxpro6000_log.txt`. Images: `docs/diagrams/qualitative_solver.png`.

| Steps | Euler time (s) | Speedup | Euler PSNR fox / sign (dB) | AB2 PSNR fox / sign (dB) |
|---:|---:|---:|---:|---:|
| 12 | 3.132 / 3.176 | 1.00× | reference | 21.8 / 17.8 |
| 10 | 2.643 / 2.667 | 1.18× | 20.5 / 19.2 | 18.0 / 12.5 |
| 9 | 2.399 / 2.414 | 1.31× | 18.1 / 17.7 | 15.0 / 12.9 |
| 8 | 2.149 / 2.157 | 1.46× | 15.2 / 17.7 | 14.3 / 12.3 |

Findings:

- Time falls linearly with steps (about 0.27 s per step). AB2 costs the same as Euler.
- AB2 is worse than Euler at every step count (lower PSNR), so the `multistep_solver` flag was removed. The model is distilled for 12-step Euler.
- Fewer steps changes the image, not just fine texture: at 8 steps the fox faces the other way and the scene changes. Each image looks fine on its own, and the "OPEN LATE" text stays legible, but it is a different sample.
- PSNR here compares different layouts, so low values mean "different image", not "bad image". No quality metric against a ground truth was computed.
- Result: `num_steps=10` (1.18×) or 8 (1.46×) is a speed option that gives a different sample, not a drop-in.

Raw logs: `results/`.

## 11. Training-free layer skipping and repeating (2026-12-20)

Hardware: RTX PRO 6000 (96 GB), HF Jobs. 1024², bf16, 12 steps, seed 0 (single seed), median of 2, all seven original flags on. PSNR is against the full 34-layer image. Log: `results/layer_schedule_rtxpro6000_log.txt`. Images: `docs/diagrams/qualitative_layer_schedule.png`.

| Schedule | Layers | Time fox / text (s) | Speedup | PSNR fox / text (dB) |
|---|---:|---|---:|---|
| full | 34 | 3.159 / 3.218 | 1.00× | reference |
| skip 14-20 | 28 | 2.663 / 2.685 | 1.19× | 10.2 / 10.4 |
| skip 12-22 | 24 | 2.308 / 2.312 | 1.37× | 9.3 / 8.2 |
| skip 24-32 | 26 | 2.480 / 2.492 | 1.27× | 4.4 / 7.0 |
| skip 8-26 | 16 | 1.572 / 1.577 | 2.0× | 8.4 / 5.1 |
| repeat 12-22 ×2 | 44 | 4.095 / 4.130 | 0.77× | 13.8 / 11.9 |
| repeat 8-26 ×2 | 52 | 4.795 / 4.865 | 0.66× | 12.3 / 11.6 |
| repeat 4-30 ×2 | 60 | 5.562 / 5.589 | 0.57× | 16.1 / 10.2 |

Findings:

- Skipping layers saves time in proportion, but every skip destroys the image (PSNR 4–10 dB): the output becomes texture or an unrelated scene, and the sign text is gone. Not viable without training.
- Repeating a middle block gives a coherent but different image and is slower, so it is not a speed idea.
- The two weight-tied schedules in the first run were identical to the full schedule (a bug in the schedule formula) and were removed.

Raw logs: `results/`.

