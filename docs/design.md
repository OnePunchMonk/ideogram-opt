# Ideogram-4.6-dev inference optimisation: design

## 1. Goal
**Goal: maximise speed on a consumer GPU (RTX 5090 target).** Losslessness is not a requirement. Lossy flags are in scope; each one is measured for fidelity and reported, not rejected.

Lower wall-clock latency of Ideogram-4.6-dev text-to-image on one GPU, at 1024×1024,
12 CFG-free steps, without changing the output (or, where it does change it, measuring
how far).

## 2. System view
```
prompt ──► tokenizer ──► Qwen3-VL-8B (13 taps) ──► llm features (53,248 ch)
                                                        │
reference image (edit only) ──► VAE encoder ──► 512-ch ref tokens
                                                        │
noise (4096×128) ──────────────────────────────┐        ▼
                                               ▼   Transformer (34 blocks, 9.28 B)
                              12 × Euler step ──► velocity ──► z ← z + v·Δt
                                                        │
                                              VAE decoder ──► 1024² image
```
Two stages dominate: the 12-step transformer loop (about 98% of FLOPs) and the one-time
text encoder pass (about 6%). The VAE decoder is measured separately, not modelled.

## 3. Where optimisation can act
| Stage | Runs | Cost driver | Lever in this repo |
|---|---|---|---|
| Text encoder | once per prompt | 36 layers over the whole packed length | W1: run only the conditioning prefix |
| Conditioning projection | every step | 53,248→4,608 over all tokens | W2: compute once |
| Rotary tables | every step | depends only on positions | W3: compute once |
| Attention mask | every layer, step | all-True for one sample | W4: drop mask (lossy, see §5) |
| LLM feature dtype | every step | fp32→bf16 cast | W5: cast once |
| Timestep schedule | every step | host sync per step | W6: precompute once |
| Autograd state | whole call | graph bookkeeping | W7: inference mode |

## 4. Design choices
- Every optimisation is a keyword flag on `Ideogram4_6Pipeline.__call__`, defaulting to the
  fast path. `False` restores the original code path, so each change can be A/B tested
  in isolation.
- Changes stay out of build, CI and quantisation code.
- Each flag has a CPU test against the old path on tiny tensors (`tests/`).
- All GPU measurements ran on an RTX PRO 6000 (Blackwell, sm_120, 96 GB) on HF Jobs.
  The target is an RTX 5090 (sm_120, 32 GB). The two share an architecture, so kernel
  behaviour should be similar, but memory-fit results do not transfer (96 GB vs 32 GB),
  and absolute timings will differ. Nothing has been measured on a 5090.

## 5. Quality contract
Each optimisation is labelled by its measured effect on the output: "lossless" (max pixel diff 0),
"near-lossless" (at most 1 level), or "lossy". The label describes the trade-off; it is not a pass or fail gate.
Every lossy flag ships with a fidelity report (mean diff, PSNR, pixels changed), so the trade-off is explicit.
See `docs/RESULTS_QUANT.md` and `docs/RESULTS_QUAL.md` for each flag.s evidence.

## 6. Risks
- GPU kernel choice can change with masks and shapes, so CPU tests do not prove GPU
  equality.
- bf16 rounding can compound over 12 steps.
- Results from one prompt pair and one seed are not a general quality claim.
