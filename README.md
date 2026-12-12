# ideogram-opt

Speed optimisations for [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), aimed at a single consumer GPU (RTX 5090, 32 GB).

Measured on an RTX PRO 6000 (Blackwell, sm_120, 96 GB), the closest card available on HF Jobs. Nothing here has run on a 5090 yet.

Fidelity is measured and reported. It is not a pass/fail gate.

## Results

1024², bf16, 12 steps, median of 3.

| Config | Time (s) | Speed | Output |
|---|---:|---:|---|
| Baseline (all flags off) | 4.692 | 1.00× | reference |
| All flags on | 3.186 | 1.47× | changes the image |

Two flags give almost all of the speedup, and both change the output:

- `truncate_llm_encode` (W1): 1.065×, changes 35–60% of pixels on short prompts.
- `elide_uniform_attn_mask` (W4): 1.326×, same range.

The other five flags are lossless (max pixel diff 0). Each is worth 0–1.6% on its own. Their combined effect was not measured.

Full tables: [docs/OPTIMISATIONS.md](docs/OPTIMISATIONS.md).

## Where the time goes

![Optimisation map](docs/diagrams/ideogram_optimisation_map.png)

A request runs the text encoder once, then 12 denoising steps, then the VAE decode.
Each step runs 34 transformer blocks. About 87% of step FLOPs are linear layers, and about 13% are attention.
No flag touches the linear layers.

![Dataflow](docs/diagrams/ideogram_dataflow.png)

## Flags

Each flag is a keyword argument on `Ideogram4_6Pipeline.__call__`. All seven are on by default. Pass `False` for the original path.

| Flag | Effect | Output | Speed |
|---|---|---|---:|
| `truncate_llm_encode` (W1) | Text encoder runs only over text positions | changes | 1.065× |
| `elide_uniform_attn_mask` (W4) | Skips the all-True mask for batch 1, so flash attention runs | changes | 1.326× |
| `precompute_llm_cond` (W2) | Conditioning projection computed once, not per step | none | 1.016× |
| `llm_features_param_dtype` (W5) | Text features cast once | none | 1.002× |
| `precomputed_timesteps` (W6) | Timestep schedule computed once | none | 1.001× |
| `precompute_rotary` (W3) | RoPE cos/sin computed once | none | 1.000× |
| `inference_mode_call` (W7) | `inference_mode` instead of `no_grad` | none | 0.998× |

## Fidelity

The baseline is deterministic: two runs match exactly. All comparisons are against the baseline at the same seed.

**Short prompts** (2 prompts, seeds 0 and 1): W1 and W4 change 35–60% of pixels, at 37–42 dB PSNR.

**Detailed prompts** (8 prompts of 60–100 words, seed 0): all-on changes 61–97% of pixels, at 17.6–37.7 dB PSNR. Lossless-only is exact on all eight.

![Detailed prompts, part 1](docs/diagrams/eval_grid_1.png)
![Detailed prompts, part 2](docs/diagrams/eval_grid_2.png)

Layout, text and main subjects survive the lossy configs on every prompt. Changes sit in fine detail, edges and colour tone. PSNR overstates the change on flat-colour art.

![Where the change lands](docs/diagrams/lossy_crops.png)

The chalkboard sign in the shopfront prompt is illegible in every config, baseline included. The checkerboard background in the poster prompt is also in the baseline, so it is a model artifact.

## Next

1. Root cause, partly done. W4 is exact under the same SDPA backend, so its difference is kernel choice. W1 changes pixels even with the backend fixed, at the same scale as bf16 noise. Open: measure the W1 feature difference directly.
2. Decide whether the lossy flags ship as opt-in. Making W4 lossless needs the masked kernel, which gives up its speed.
3. VAE decode is 0.088 s at 1024² (about 3%). The magic-prompt path is not measured yet and needs an OpenRouter key.

## Repository

```
docs/
  design.md            goal, levers, fidelity policy, risks
  architecture.md      transformer and sampler architecture, with file:line references
  OPTIMISATIONS.md     each flag: prediction, measurement, fidelity
  diagrams/            Excalidraw sources and PNG renders
src/ideogram4/         modified package (flags in pipeline_ideogram4_6.py and modeling_ideogram4_6.py)
tests/                 CPU equality tests for each flag
bench/                 HF Jobs scripts and chart builders
results/               raw job logs
```

## Running

```bash
pip install -e .
pytest tests/test_fast_path_flags.py    # CPU, about 4 s, Python 3.12
```

GPU runs use `bench/` on HF Jobs. The model is gated on Hugging Face: accept the license and set `HF_TOKEN`.

## Upstream and license

`src/ideogram4/` is a modified copy of [ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6), licensed under Apache 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights have their own license on Hugging Face and are not included.
