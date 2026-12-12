# ideogram-opt

Speed work on [Ideogram-4.6-dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) for a single consumer GPU.
The goal is the largest speedup on an RTX 5090 (32 GB). Output fidelity is measured and reported, not used as a pass/fail gate.

Measured on an RTX PRO 6000 (Blackwell, sm_120, 96 GB) because that is the closest card on HF Jobs. Nothing here has been run on a 5090.

| Setting | Time (s) | Speed | Output change |
|---|---:|---:|---|
| Baseline (all flags off) | 4.692 | 1.00× | none (reference) |
| All flags on | 3.186 | 1.47× | changes the image |
| Lossless flags only | ~4.6 | ~1.02× | none (exact, max diff 0) |

Source: 1024², bf16, 12 steps, median of 3. Details in [docs/OPTIMISATIONS.md](docs/OPTIMISATIONS.md).

## Where the time goes

![Optimisation map](docs/diagrams/ideogram_optimisation_map.png)

One request runs the text encoder once, then the 12-step denoising loop, then the VAE decode.
The loop is where the time goes: each step is one pass through 34 transformer blocks.
About 87% of step FLOPs are linear layers (QKV, output projection, SwiGLU), and about 13% are attention.
No flag touches the linear layers, so the speed available from flags is limited to the text encoder,
the attention mask, and per-step overhead.

![Dataflow](docs/diagrams/ideogram_dataflow.png)

## The flags

Each optimisation is a keyword argument on `Ideogram4_6Pipeline.__call__`. All seven are on by default.
Pass `False` to get the original code path.

| Flag | What it does | Effect on output | Speed (run 1) |
|---|---|---|---:|
| `truncate_llm_encode` (W1) | Runs the text encoder only over text positions, not the full packed sequence | changes image | 1.065× |
| `elide_uniform_attn_mask` (W4) | Skips the all-True attention mask for batch 1, so the flash kernel is used | changes image | 1.326× |
| `precompute_llm_cond` (W2) | Computes the 53,248→4,608 conditioning projection once instead of every step | none | 1.016× |
| `llm_features_param_dtype` (W5) | Casts text features to the parameter dtype once | none | 1.002× |
| `precomputed_timesteps` (W6) | Computes the timestep schedule once, with no per-step host sync | none | 1.001× |
| `precompute_rotary` (W3) | Computes RoPE cos/sin once | none | 1.000× |
| `inference_mode_call` (W7) | Uses `inference_mode` instead of `no_grad` | none | 0.998× |

The two lossy flags are the whole speed gain. The five lossless flags together add about 2%.

## Fidelity

Output changes are measured against the baseline at the same seed. The baseline is deterministic: two runs match exactly.

**Short prompts** (two prompts, seeds 0 and 1): the two lossy flags change 35–60% of pixels, at PSNR 37–42 dB.

**Detailed prompts** (eight prompts, 60–100 words each, seed 0): all-on changes 61–97% of pixels, at PSNR 17.6–37.7 dB.

![Detailed prompts](docs/diagrams/eval_text_grid.png)

Layout and lettering survive on the three text-heavy prompts shown above. The chalkboard sign is illegible in every config, baseline included.
The poster checkerboard background is in the baseline too, so it comes from the model. PSNR overstates the change on flat-colour art.

![Where the change lands](docs/diagrams/lossy_crops.png)

The lossy change sits on edges and structure: a distant treeline, a door frame, a cornice. It does not move the main subject.

Open question: the root cause. The lossy flags are a kernel change, a logic change, or both. Not yet isolated.

## Repository layout

```
docs/
  design.md          goal, levers, fidelity policy, risks
  architecture.md    transformer and sampler architecture, with file:line references
  OPTIMISATIONS.md   each flag: prediction, measured result, fidelity
  diagrams/          Excalidraw sources and PNG renders
src/ideogram4/       modified package; flags live in pipeline_ideogram4_6.py and modeling_ideogram4_6.py
tests/               CPU equality tests for every flag (17 pass, Python 3.12, torch 2.15)
bench/               HF Jobs scripts: timing and profiling, fidelity, qualitative, detailed eval, chart builders
results/             raw job logs
```

## Running

```bash
pip install -e .
pytest tests/test_fast_path_flags.py          # CPU, about 4 s
python bench/bench.py                         # needs a CUDA GPU and the model weights
```

The model is gated on Hugging Face. Accept the license and set `HF_TOKEN` first.

## Upstream and license

`src/ideogram4/` is a modified copy of the upstream project at
[ideogram-oss/ideogram4.6](https://github.com/ideogram-oss/ideogram4.6), licensed under Apache 2.0.
See [LICENSE](LICENSE) and [NOTICE](NOTICE). The model weights have their own license on Hugging Face and are not included here.

## Status

- Flags W1 and W4 stay on by default in code. Turning them off is one keyword argument.
- Not measured yet: VAE decode time, and the magic-prompt path.
- Not measured yet: any card other than the RTX PRO 6000.
