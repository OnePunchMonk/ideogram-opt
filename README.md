# ideogram-opt

Speed optimisations for [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) on an NVIDIA RTX PRO 6000 (Blackwell, sm_120, 96 GB).

All numbers below were measured on that card, on HF Jobs.

## Before and after

![Before and after, four prompts](docs/diagrams/prepost_4prompts.png)

Same prompt and seed. Before = all flags off. After = the seven original flags, `fp8_fused_mlp` and `compile_transformer`. Text holds; layout and fine detail can shift, so these are lossy. RTX PRO 6000, 1024², bf16, 12 steps, seed 0 (single seed).

| Prompt | Before (s) | After (s) | Speedup | PSNR vs before (dB) |
|---|---:|---:|---:|---:|
| Bookshop street | 4.789 | 2.237 | 2.14× | 24.2 |
| Lisbon poster | 4.783 | 2.233 | 2.14× | 16.0 |
| Fox in snow | 4.707 | 2.228 | 2.11× | 29.0 |
| Cafe sign | 4.705 | 2.240 | 2.10× | 22.7 |

Low PSNR means the image differs, not that it is bad: no ground-truth quality metric was computed.

## Result

1024², bf16, 12 steps, median of 3, short prompt, RTX PRO 6000.

| Config | Time (s) | Speedup | Output |
|---|---:|---:|---|
| Baseline (all flags off) | 4.692 | 1.00× | reference |
| Seven original flags (default) | 3.186 | 1.47× | changes the image |
| + `fp8_fused_mlp` (vs 3.152 s reference) | 2.610 | 1.21× on top | changes the image |
| + `fp8_fused_mlp` + `compile_transformer` | 2.225 | 1.42× on top | changes the image |

Two of the seven flags give almost all of that first 1.47×: W1 `truncate_llm_encode` (1.065×) and W4 `elide_uniform_attn_mask` (1.326×). Both change the output. The other five are exact.

## What was tried

| Idea | Result | Kept |
|---|---|---|
| `torch.compile` alone | 1.076×, changes output | flag, off by default |
| CUDA graphs | 0.993×, exact | flag, no gain |
| `fuse_swiglu` | 1.007×, exact | flag, off by default |
| Lazy FP8 weight prep | peak memory 46.9 to 38.2 GB when `fp8_linear` is off | always on |
| Fewer steps (`num_steps` 10 / 8) | 1.18× / 1.46×, layout changes | existing knob |
| 2nd-order multistep solver | worse than Euler at every step count | removed |
| NVFP4 (torchao) | 2.49× on one MLP, 24.6% error | not integrated |
| SageAttention | head_dim 256 unsupported | not integrated |
| Step caching, VAE compile, text-encoder offload | ruled out by probes | no |
| Training-free layer skipping | up to 2.0× but PSNR 4-10 dB, image breaks | no |

Peak memory is 38 GB (43.6 GB with `fp8_fused_mlp`), more than a 32 GB card holds. Full numbers: [docs/RESULTS_QUANT.md](docs/RESULTS_QUANT.md). Images: [docs/RESULTS_QUAL.md](docs/RESULTS_QUAL.md).

## Documents

| File | Contents |
|---|---|
| [docs/design.md](docs/design.md) | Goal, levers, fidelity policy, risks |
| [docs/architecture.md](docs/architecture.md) | Transformer and sampler, with file:line references |
| [docs/OPTIMISATIONS.md](docs/OPTIMISATIONS.md) | Flag reference and defaults |
| [docs/RESULTS_QUANT.md](docs/RESULTS_QUANT.md) | Timings, FLOPs, SDPA, FP8, magic prompt |
| [docs/RESULTS_QUAL.md](docs/RESULTS_QUAL.md) | Visual comparisons and pixel fidelity |
| [docs/diagrams/](docs/diagrams/) | Excalidraw sources and PNG renders |

## Layout

```
src/ideogram4/   modified package; flags in pipeline_ideogram4_6.py and modeling_ideogram4_6.py
tests/           CPU equality tests for each flag
bench/           HF Jobs benchmark and chart scripts
results/         raw job logs
```

## Running

```bash
pip install -e .
pytest tests/test_fast_path_flags.py   # CPU, about 4 s, Python 3.12
```

GPU runs use `bench/` on HF Jobs. The model is gated on Hugging Face: accept the license and set `HF_TOKEN`.

## Upstream and license

`src/ideogram4/` is a modified copy of [ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6), Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights have their own license and are not included.
