> Status note: this document was written before GPU measurement. Where it says "exact" for W1 or W4, the GPU results in `docs/RESULTS_QUANT.md` and `docs/RESULTS_QUAL.md` take precedence.

# Ideogram-4.6-dev: transformer and sampler architecture (source-verified)

Source: `github.com/ideogram-oss/ideogram4.6` at clone depth 1, cloned to
`/private/tmp/claude-501/s/957212932897/scratchpad/repo`. Every claim below cites
`file:line` in that clone. Anything not cited is inference and is labelled as such.
Target: one RTX 5090 (32 GB, sm_120); measured on RTX PRO 6000 (96 GB, sm_120). 1024×1024 text-to-image, 12 steps, CFG-free.

---

## 1. Fixed numbers (from code)

| Item | Value | Where |
|---|---|---|
| Transformer width `emb_dim` | 4608 | `modeling_ideogram4_6.py:26` |
| Layers | 34 blocks | `:27` |
| Heads / head_dim | 18 / 256 | `:28`, `:280` |
| FFN intermediate | 12288 (SwiGLU) | `:29` |
| AdaLN dim | 512 | `:30` |
| Output latent channels `in_channels` | 128 = 32 VAE ch × 2×2 patch | `modeling_ideogram4_6.py:33` |
| Reference token channels `ref_in_channels` | 512 = 32 VAE ch × 4×4 patch | `modeling_ideogram4_6.py:35` |
| LLM feature dim | 4096 × 13 taps = 53,248 | `:39`, `constants.py` |
| RoPE theta / mrope_section | 5,000,000 / (24, 20, 20) | `:41-42` |
| Output patch (`patch_size`) | **2** (not 4) | `pipeline:308` |
| Reference patch (`reference_patch_size`) | 4 | `pipeline:309` |
| VAE downsample (`ae_scale_factor`) | 8 | `pipeline:310` |
| Output image token footprint | 2×8 = **16 px per side → 1024² = 64×64 = 4,096 output tokens** | `pipeline:` `_build_inputs` (`pixels_per_side = patch_size * ae_scale_factor`) |
| Reference token footprint | 4×8 = 32 px per side → 1 token per 32×32 px | `pipeline` `_reference_pixels_per_side` |
| Max text tokens | 2,048 | `pipeline:311` |
| Sampler preset | `V4_6_TURBO_12`: 12 steps, mu=1.25, std=2.25, alpha=0.25 | `sampler_configs.py` |
| Qwen3-VL tap layers | (0,3,6,9,12,15,18,21,24,27,30,33,35) | `constants.py` |
| Autoencoder | conv VAE, ch_mult [1,2,4,4], 2 res blocks/level, z_channels 32, GroupNorm(32) | `autoencoder.py:15-22` |

**Parameter check (computed from the config above):** 264.3 M per block × 34 = 8.99 B,
plus projections, timestep MLP and AdaLN ≈ **9.28 B**. This matches the card's
"9.3B", so the config and the param count agree.

Per-block parameter breakdown (`modeling_ideogram4_6.py:175-218`):

| Module | Shape | Params |
|---|---|---|
| `attention.qkv` (no bias) | 4608 → 13824 | 63.7 M |
| `attention.o` (no bias) | 4608 → 4608 | 21.2 M |
| `feed_forward.w1,w3` (no bias) | 4608 → 12288 each | 56.6 M each |
| `feed_forward.w2` (no bias) | 12288 → 4608 | 56.6 M |
| `adaln_modulation` (bias) | 512 → 18432 | 9.4 M |
| `attention_norm1/2`, `ffn_norm1/2` (RMSNorm) | 4608 each | ~0 |
| `attention.norm_q/k` (RMSNorm per head) | 256 each | ~0 |

Non-block parameters: `llm_cond_proj` 53,248 → 4608 (**245 M**, about 2.6% of total), `t_embedding` 42.5 M,
`input_proj` 128 → 4608, `ref_latent_proj` 512 → 4608, `final_layer`.

---

## 2. Sequence packing (what the transformer actually sees)

One sample is packed into a single sequence of length **L = cond_len + 4096**, where
`cond_len = max over batch of (num_text + num_ref)` (`pipeline` `_build_inputs`).

```
index:   [ pad | text tokens (LLM) | reference latent tokens | output image tokens (4096) ]
           |<---------------- cond_len ---------------------->|
indicator:   -1      3 (LLM)                5 (REF)                 2 (OUTPUT)
segment_id:  -1        1                     1                       1
position:    (0,0,0) (t,t,t) text index     ref grid + num_text     (0, h+65536, w+65536)
```

Constants: `OUTPUT_IMAGE_INDICATOR=2`, `LLM_TOKEN_INDICATOR=3`, `INPUT_IMAGE_LATENT_INDICATOR=5`,
`SEQUENCE_PADDING_INDICATOR=-1`, `IMAGE_POSITION_OFFSET=65536` (`constants.py`).

Each token type is **zero-masked** and projected into the same 4608 space, then summed
(`modeling_ideogram4_6.py:369-396`):

```
h = input_proj(x) * out_mask            # noise tokens, 128 -> 4608
  + llm_cond_proj(RMSNorm(llm)) * llm_mask   # text, 53248 -> 4608
  + ref_latent_proj(ref) * ref_mask     # ref, 512 -> 4608
  + Emb_out(indicator==2) + Emb_ref(indicator==5)   # 2-row learned tables
```

**Consequence:** every projection runs over all L positions every step, and the masks
then zero out most of the result. See section 6.

---

## 3. Text path (runs ONCE per prompt, `pipeline` `__call__` → `_encode_text`)

1. Chat template: `<|im_start|>user\n{prompt}<|im_end|>\n` plus `<|im_start|>assistant\n` when there are no reference images (`_tokenize`).
2. `token_ids` has shape **(B, total_seq_len)** = (B, cond_len + 4096), not (B, num_text).
   `_build_inputs` fills the text slice and leaves image and reference slots at 0.
3. `_get_qwen3_vl_embeddings` runs `embed_tokens` and then all 36 Qwen3-VL decoder layers over the **full (B, L) sequence** under `no_grad`. It captures the hidden states of layers 0,3,…,33,35 (13 taps). It does **not** call `lm_head`.
4. `_encode_text` stacks taps to `(B, L, 13×4096)`, multiplies by the LLM mask to zero non-text positions, and casts to **float32**.

Tensor sizes (L = 4196 for a 100-token prompt):
- Stacked features `(1, 4196, 53248)` fp32 = **893 MB**. The stack is cast to fp32 and then carried into the loop.
- Qwen3-VL-8B FLOPs over the packed length ≈ 2 × 8 B × 4196 ≈ **67 TFLOP**. Over just the 100 text tokens it would be about 1.6 TFLOP.

The text tokens are at the front of the sequence (`[pad | text | ref | image]`). Causal attention means
text positions never attend to anything on their right, so the image and ref positions after
`cond_len` have no effect on the text features. Those positions are zeroed afterwards anyway.

---

## 4. Reference path (only in edit mode, `_encode_reference_image`)

- Image → RGB → `x/127.5 - 1` → `autoencoder.encoder` (÷8 spatially, 32 ch; the encoder emits mean+logvar, only mean is kept).
- Normalise with `LATENT_SHIFT/LATENT_SCALE` (128-dim, per 2×2×32 slot).
- Re-pack into 4×4 blocks: `(grid_h·grid_w, 512)`.
- Reference grid is at most 20,480 tokens and each reference side at most 4096 px.

---

## 5. Noise path and sampler (`__call__`)

- `z ∈ R^{B×4096×128}` fp32 ~ N(0,1), seeded by `torch.Generator`.
- Schedule: `LogitNormalSchedule(mean = mu + alpha·ln(pixels / 512²), std)`. For 1024² the mean shift is `0.25·ln(4) ≈ 0.35`, so mean ≈ 1.60. Clamped to [t_min, t_max] (`scheduler.py`).
- Euler flow-matching: for i = 11…0, `t = schedule(step[i+1])`, `s = schedule(step[i])`, `z ← z + v·(s − t)`. **CFG-free: one transformer call per step.**
- Each step calls `.item()` twice on the schedule (host sync, cheap but serialising).
- Per step the transformer input is `packed_z = cat([zeros(B, cond_len, 128), z], dim=1)` in fp32, rebuilt every step.

---

## 6. Transformer forward, one call (`Ideogram4_6Transformer.forward`, `:321-406`)

Shapes: B=1, L = cond_len + 4096 ≈ 4200, D = 4608, H = 18, d = 256.

| Step | Op | Input → output | Runs per step? |
|---|---|---|---|
| a | cast x, t, llm, ref to param dtype (bf16) | llm (1,L,53248) fp32→bf16 ≈ 447 MB write | yes |
| b | masks ×3 | — | yes |
| c | `input_proj`, `ref_latent_proj` over all L | (1,L,128)→(1,L,4608) | yes (cheap) |
| d | `t_embedding` (sinusoid + 2 Linear) → `adaln_proj` → SiLU | (1,1,4608)→(1,1,512) | yes (tiny) |
| e | `llm_cond_norm` (RMSNorm) + **`llm_cond_proj` over all L** | (1,L,53248)→(1,L,4608), **2.06 TFLOP** | **yes, wasteful** |
| f | sum of 3 streams + 2 indicator embeddings | (1,L,4608) | yes |
| g | `rotary_emb(position_ids)` → cos, sin (1,L,256) | depends only on positions | **yes, wasteful** |
| h | 34 × block | (1,L,4608) → (1,L,4608) | yes (dominant) |
| i | `final_layer`: LayerNorm → AdaLN scale → Linear 4608→128 | (1,L,128) fp32 | yes |
| j | slice `out[:, cond_len:]` → velocity for 4096 image tokens | (1,4096,128) | yes |

### One block (`Ideogram4_6TransformerBlock.forward`, `:195-218`)

```
mod = adaln_modulation(adaln_input)            # (1,1,512) -> (1,1,18432), split 4
scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4)
gate = tanh(.),  scale = 1 + .                 # per sample, broadcast over L

x  = x + gate_msa * RMSNorm2(Attn( RMSNorm1(x) * scale_msa ))
x  = x + gate_mlp * RMSNorm4(MLP( RMSNorm3(x) * scale_mlp ))
```

Attention (`Ideogram4_6Attention.forward`, `:133-161`):

```
qkv = Linear(4608 -> 13824)(x) -> view (B,L,3,18,256) -> q,k,v
q = RMSNorm_256(q);  k = RMSNorm_256(k)         # per-head QK-norm
transpose to (B,18,L,256)
q,k = RoPE(q,k, cos, sin)                       # MRoPE, interleaved sections (24,20,20)
attn_mask = (seg[:,:,None] == seg[:,None,:])[:,None]   # (B,1,L,L) bool, BUILT EVERY CALL
out = SDPA(q, k, v, attn_mask=attn_mask)        # arbitrary mask
out = Linear(4608 -> 4608)(out)
```

MLP (`:171-172`): `w2( silu(w1 x) * w3 x )`, 4608 → 12288 → 4608.

### Cost model (B=1, 1024², L = 4196 for a 100-token prompt, from the config)

| Quantity | Per step | 12 steps |
|---|---|---|
| Block linear FLOPs (2 × 8.99 B × L) | 75.4 TFLOP | 905 TFLOP |
| Attention FLOPs (4·L²·D × 34) | 11.0 TFLOP (12.8% of step) | 132 TFLOP |
| `llm_cond_proj` FLOPs over all L (wasted on 4096 image positions) | 2.06 TFLOP | 24.7 TFLOP |
| DiT total | ~88 TFLOP | ~1,060 TFLOP |
| Qwen3-VL over packed length (once) | — | ~67 TFLOP (≈6% of total) |

Notes:
- Attention is **about 13%** of compute at 4096 image tokens. The earlier estimate of 3–5% assumed 1024 image tokens (2×2 patches were ignored) and is wrong.
- A 1024² image has 4096 output tokens, not 1024.

---

## 7. VAE decode (`_decode`)

- `z · latent_scale + latent_shift` (fp32), then unpatch `(B,4096,128) → (B,32,128,128)`.
- `autoencoder.decoder` in `self.dtype` (bf16). Clamp, `(x+1)·127.5`, round, uint8.
- Output is moved to CPU as numpy and wrapped as PIL (`.cpu().numpy()`, 3 MB).
- The decoder is conv + GroupNorm, not a transformer. Its cost is not computed here, only measured.

---

## 8. Attention and the mask: why the kernel choice matters

- `attn_mask` is **always** passed to SDPA, even when all segment ids are 1. With B=1 and no padding (`pad_len = 0`, `_build_inputs`), the mask is all True and has no effect.
- A non-null `attn_mask` rules out FlashAttention on most builds. PyTorch then uses the memory-efficient or math kernel. **Not verified here: which kernel PyTorch picks on sm_120 for this call. Needs a profiler trace.**
- The mask is rebuilt at every one of the 34 layers and at each of the 12 steps: 408 times per image.

---

## 9. Where the waste is (ranked by FLOPs, exact-result candidates first)

| # | Waste | Where | Size (per 1024², 100-token prompt) | Exact? |
|---|---|---|---|---|
| W1 | Qwen3-VL runs over the full packed length (cond + 4096 image slots), though only text positions are used | `_build_inputs` → `token_ids` shape; `_encode_text` | ~67 TFLOP of ~1,130 total ≈ **6%** of FLOPs | Exact on CPU (3e-8). **Lossy on GPU**: 35–60% of pixels change (see OPTIMISATIONS.md) |
| W2 | `llm_cond_proj` (53,248→4608) + `llm_cond_norm` recomputed every step on all L | `forward` step e | 2.06 TFLOP/step ≈ **2.3%** of total | **Yes**: compute once on the text positions, reuse |
| W3 | `rotary_emb` cos/sin recomputed every step; positions don't change | `forward` step g | small (~0.1%) | **Yes**: cache per (B, L) |
| W4 | Attention mask built and passed at every layer and step; with B=1 it is all True | `Attention.forward` | mask build small; kernel choice matters more | **Lossy on GPU**: 40–60% of pixels change (see OPTIMISATIONS.md) |
| W5 | fp32 `llm_features` (893 MB) cast to bf16 every step | forward step a | ~447 MB write per step, memory-bound | **Yes**: store as bf16 once |
| W6 | Host `.item()` ×2 per step | `__call__` | a few µs each | Yes, cosmetic |

W1 and W2 looked like the cleanest candidates. W2 is lossless on the GPU (measured). W1 is not:
it changes the image on the GPU, and its cause is not yet isolated. Status per item is in
`docs/RESULTS_QUANT.md` and `docs/RESULTS_QUAL.md`.

---

## 10. Open questions (must be answered before any GPU claim)

1. Does `_get_qwen3_vl_embeddings` slice or not? The code shown does not slice, so `token_ids` runs at full length. Confirm with a shape print on one real call.
2. Which SDPA backend does PyTorch pick for the 4196×4196 masked call on sm_120? Need a `torch.profiler` kernel name.
3. Is `cond_len` the same for every prompt in a batch of 1? Yes by construction (`max` over one sample). Confirm the pad path is dead for B=1.
4. Magic prompt (`magic_prompt.py`, `lora_magic_prompt.py`) is on by default in the CLI. It is a separate LLM call (OpenRouter or local LoRA). It is outside this LLD's timing and must be excluded from baselines.
5. Snapback (`snapback.py`) and the caption verifier (`caption_verifier.py`) add host-side work per image. Measure separately.
6. The VAE decoder cost has not been measured on either card.

---

## 11. Reproduction hooks

- Load: `Ideogram46Pipeline.from_pretrained(...)`; the transformer is `pipe.conditional_transformer`, the encoder is `pipe.text_encoder`, the VAE is `pipe.autoencoder`.
- Shape probe: wrap `_encode_text` and `Ideogram4_6Transformer.forward` with forward hooks that print `token_ids.shape`, `llm_features.shape`, `attn_mask` (if passed) and `position_ids.shape` for one call.
- Profiler: `torch.profiler.profile(activities=[CPU, CUDA], record_shapes=True)` around one `__call__` with `num_steps=12` and the magic prompt off.
