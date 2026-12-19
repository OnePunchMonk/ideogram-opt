# Optimisation flags

Each optimisation is a keyword argument on `Ideogram4_6Pipeline.__call__`. Pass `False` to use the original code path.
Results are in [RESULTS_QUANT.md](RESULTS_QUANT.md) and [RESULTS_QUAL.md](RESULTS_QUAL.md).

## Default state

All seven original flags (W1–W7) are on by default in code. W1 (`truncate_llm_encode`) and W4 (`elide_uniform_attn_mask`) change the output. The other five give identical output.

The newer flags (`compile_transformer`, `cuda_graphs`, `sdpa_backend`, `fp8_linear`) are off by default. `compile_transformer` and `fp8_linear` change the output. `cuda_graphs` is exact but gives no speedup. `sdpa_backend` is off by default.

Always on, no flag: `llm_cond_proj` runs on LLM-token rows only, and `final_layer` runs on image tokens only (`output_start`). Neither gave a measurable speedup (Stage A, RESULTS_QUANT section 7).

## The seven original flags

| Flag | Effect | Output | Speedup (short prompt) |
|---|---|---|---:|
| `truncate_llm_encode` (W1) | Text encoder runs only over text positions | changes | 1.065× |
| `elide_uniform_attn_mask` (W4) | Skips the all-True mask for batch 1, so flash attention runs | changes | 1.326× |
| `precompute_llm_cond` (W2) | Conditioning projection computed once | none | 1.016× |
| `llm_features_param_dtype` (W5) | Text features cast once | none | 1.001× |
| `precomputed_timesteps` (W6) | Timestep schedule computed once | none | 1.000× |
| `precompute_rotary` (W3) | RoPE cos/sin computed once | none | 1.000× |
| `inference_mode_call` (W7) | `inference_mode` instead of `no_grad` | none | 0.998× |

## Newer flags

| Flag | Effect | Output |
|---|---|---|
| `compile_transformer` | `torch.compile` on the DiT forward | changes (max diff 46–156) |
| `cuda_graphs` | Captures the per-step call in a CUDA graph | none |
| `sdpa_backend` | `auto`, `flash` or `cudnn` for SDPA | `flash` changes output when the mask is removed |
| `fp8_linear` | Rowwise W8A8 FP8 for QKV, O and SwiGLU. Weights are prepared on the first call, not at load | changes; slower on this card |
| `fuse_swiglu` | `w1` and `w3` as one GEMM over a fused weight (views, no extra memory) | none in the measured run (diff 0); 1.007× |
| `offload_text_encoder` | Qwen3-VL moves to CPU after the text encode, back on the next call. For 32 GB cards. Not for 4-bit encoders | none; speed and VRAM not yet measured |

## W1 and W4: what is known

- **W4** gives identical output to the baseline when both use the same SDPA backend. Its difference comes from the flash kernel, not the mask logic.
- **W1** gives text features within one bf16 rounding step of the full run (0.12% of the largest feature). The sampler amplifies that rounding into the pixel changes.

Whether to ship these as opt-in is still open.
