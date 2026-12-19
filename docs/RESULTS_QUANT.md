# Quantitative results

Hardware: NVIDIA RTX PRO 6000 (Blackwell, sm_120, 96 GB) on HF Jobs. Target card is an RTX 5090 (32 GB); no 5090 measurements exist.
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

- All seven original flags without FP8 on main, to match 3.186 s. Needs one bench change and one job.
- NVFP4 and feature caching from the external review are not measured.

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
- 38 GB peak still does not fit an RTX 5090 (32 GB). `offload_text_encoder` is the first step toward that and is not yet measured.

Raw logs: `results/`.
