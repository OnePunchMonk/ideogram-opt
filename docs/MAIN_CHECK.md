# Main-branch GPU check (RTX PRO 6000, bf16, 1024², 12 steps)

Job `6b1d720083f78225c4a18a3d` (`bench/bench.py`), log `results/main_bench_log.txt`.

## Defaults reproduce the earlier numbers

| Config | Earlier (s) | Main (s) | Difference |
|---|---:|---:|---:|
| Baseline, all flags off (short prompt) | 4.692 | 4.689 | −0.06% |

## All-on is not like-for-like

The benchmark's `FLAGS` list now includes `fp8_linear`, so "all on" also turns on FP8. The earlier 3.186 s / max diff 64 was measured without FP8.

| Config | Main (s) | Max diff vs baseline | Peak GB |
|---|---:|---:|---:|
| all on, including `fp8_linear` (short) | 3.202 | 189 | 46.98 |
| all on, including `fp8_linear` (medium) | 3.222 | 224 | 46.99 |

Not measured: all seven original flags without FP8. That needs one bench change and one job.

## Per-flag on main (short prompt)

| Flag | Median (s) | Max diff |
|---|---:|---:|
| truncate_llm_encode | 4.412 | 169 |
| precompute_llm_cond | 4.619 | 0 |
| precompute_rotary | 4.692 | 0 |
| elide_uniform_attn_mask | 3.552 | 168 |
| llm_features_param_dtype | 4.688 | 0 |
| precomputed_timesteps | 4.693 | 0 |
| inference_mode_call | 4.705 | 0 |
| fp8_linear | 4.750 | 175 |

## Peak memory

Peak is 46.9 GB on main, against 38.3 GB in the earlier runs. The baseline also shows 46.9 GB, so this is a change in the measurement or in allocations on main. It is not explained yet.

## SDPA benchmark on main

Job `6b1d75dacc12545d6565c6f2` (`bench/bench_sdpa_backend.py`), log `results/main_sdpa_log.txt`. Completed without errors.

Availability at head_dim 256:

| Backend | No mask (batch 1) | With block mask |
|---|---|---|
| flash | ok | unavailable |
| memory-efficient | ok | ok |
| cuDNN | unavailable | unavailable |

Per-layer attention time, median of 5:

| Backend | No mask (ms) | With mask (ms) |
|---|---:|---:|
| flash | 1.159 | unavailable |
| memory-efficient | 3.423 | 4.250 |
| cuDNN | unavailable | unavailable |

End-to-end A/B, 1024², 12 steps, seed 0, "fox" prompt. Reference: memory-efficient with the mask kept.

| Config | Max pixel diff | Pixels changed % |
|---|---:|---:|
| Reference (memory-efficient, mask kept) | 0 | 0 |
| `elide_uniform_attn_mask` (flash, mask removed) | 51 | 91.3 |
| `sdpa_backend=flash` + elide | 51 | 91.3 |
| `sdpa_backend=cudnn` (either mask setting) | unavailable | — |
