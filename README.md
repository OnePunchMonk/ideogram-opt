# ideogram-opt

Speed optimisations for [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) on an NVIDIA RTX PRO 6000 (Blackwell, sm_120, 96 GB).

All numbers below were measured on that card, on HF Jobs.

## Result

1024², bf16, 12 steps, median of 3.

| Config | Time (s) | Speedup | Output |
|---|---:|---:|---|
| Baseline (all flags off) | 4.692 | 1.00× | reference |
| Current defaults (all seven flags on) | 3.186 | 1.47× | changes the image |

Two flags give almost all of the speedup: W1 `truncate_llm_encode` (1.065×) and W4 `elide_uniform_attn_mask` (1.326×). Both change the output. The other five are exact.

Stage A re-run (2026-12-19, same card): `torch.compile` 1.076×, CUDA graphs 0.993×, `fuse_swiglu` 1.007×. FP8 weights are now prepared lazily, which removes about 9 GB of peak memory when `fp8_linear` is off (46.9 to 38.2 GB). 38 GB is more than a 32 GB card holds.

Fused FP8 SwiGLU (`fp8_fused_mlp`, lossy): 1.208× alone, 1.417× with `compile_transformer` (reference 3.152 s, short prompt, same card). Peak memory rises about 5.8 GB. NVFP4 (24.6% MLP error) and SageAttention (head_dim 256 unsupported) were probed and not integrated.

Fewer steps (`num_steps`): 10 steps 1.18×, 8 steps 1.46×, but the image changes (different layout at 8 steps). A 2nd-order multistep solver was measured worse than Euler and removed.

Training-free layer skipping (up to 2.0× faster) destroys the image (PSNR 4–10 dB); repeating layers is slower and changes the image. Not viable without training.

Full numbers: [docs/RESULTS_QUANT.md](docs/RESULTS_QUANT.md). Images: [docs/RESULTS_QUAL.md](docs/RESULTS_QUAL.md).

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
