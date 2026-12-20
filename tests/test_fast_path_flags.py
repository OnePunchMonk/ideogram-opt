"""Tests for the output-preserving inference-optimisation flags (W1-W7).

Every flag on ``Ideogram4_6Pipeline.__call__`` defaults to the new fast path;
these tests check each flag against the old path (flag off) on tiny random
tensors on CPU. Run with: python -m pytest tests (after pip install -e .)
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen3VLConfig, Qwen3VLModel

from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams
from ideogram4.constants import (
  IMAGE_POSITION_OFFSET,
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
  QWEN3_VL_ACTIVATION_LAYERS,
  SEQUENCE_PADDING_INDICATOR,
)
from ideogram4.modeling_ideogram4_6 import (
  Ideogram4_6Attention,
  Ideogram4_6Config,
  Ideogram4_6Transformer,
)
from ideogram4.pipeline_ideogram4_6 import (
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
)
from ideogram4.scheduler import get_schedule_for_resolution, make_step_intervals

_TEXT_HIDDEN_SIZE = 8
_CAPTION = "a dog is dancing"

ALL_FLAGS = [
  "truncate_llm_encode",
  "precompute_llm_cond",
  "precompute_rotary",
  "elide_uniform_attn_mask",
  "llm_features_param_dtype",
  "precomputed_timesteps",
  "inference_mode_call",
]


def _tiny_transformer_config() -> Ideogram4_6Config:
  return Ideogram4_6Config(
    emb_dim=32,
    num_layers=2,
    num_heads=4,
    intermediate_size=32,
    adanln_dim=16,
    llm_features_dim=_TEXT_HIDDEN_SIZE * len(QWEN3_VL_ACTIVATION_LAYERS),
    rope_theta=10_000,
    mrope_section=(2, 1, 1),
  )


def _tiny_pipeline() -> Ideogram4_6Pipeline:
  torch.manual_seed(0)
  transformer = Ideogram4_6Transformer(_tiny_transformer_config()).eval()
  text_encoder = Qwen3VLModel(
    Qwen3VLConfig(
      text_config={
        "hidden_size": _TEXT_HIDDEN_SIZE,
        "num_hidden_layers": max(QWEN3_VL_ACTIVATION_LAYERS) + 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 16,
        "head_dim": 8,
        "vocab_size": 151936,
        "max_position_embeddings": 256,
        "rope_theta": 10_000.0,
      },
      vision_config={
        "hidden_size": 8,
        "depth": 2,
        "num_heads": 2,
        "intermediate_size": 16,
        "out_hidden_size": _TEXT_HIDDEN_SIZE,
        "patch_size": 14,
      },
    )
  ).eval()
  tokenizer = AutoTokenizer.from_pretrained(
    "hf-internal-testing/tiny-random-Qwen2VLForConditionalGeneration"
  )
  autoencoder = AutoEncoder(
    AutoEncoderParams(resolution=64, ch=32, num_res_blocks=1)
  ).eval()
  return Ideogram4_6Pipeline(
    conditional_transformer=transformer,
    text_encoder=text_encoder,
    text_tokenizer=tokenizer,
    autoencoder=autoencoder,
    config=Ideogram4_6PipelineConfig(min_image_side=64),
    device=torch.device("cpu"),
    dtype=torch.float32,
  )


@pytest.fixture(scope="module")
def pipe() -> Ideogram4_6Pipeline:
  return _tiny_pipeline()


def _max_pixel_diff(a: Image.Image, b: Image.Image) -> int:
  import numpy as np

  return int(np.abs(np.asarray(a, dtype=np.int16) - np.asarray(b, dtype=np.int16)).max())


def _generate(pipe: Ideogram4_6Pipeline, **overrides: Any) -> Image.Image:
  kwargs: dict[str, Any] = {
    "height": 64,
    "width": 64,
    "num_steps": 2,
    "seed": 0,
  }
  kwargs.update(overrides)
  return pipe(_CAPTION, **kwargs)[0]


def _random_transformer_inputs(
  config: Ideogram4_6Config, *, batch_size: int = 1, seq_len: int = 6, seed: int = 0
) -> dict[str, torch.Tensor]:
  generator = torch.Generator().manual_seed(seed)
  llm_features = torch.randn(
    batch_size, seq_len, config.llm_features_dim, generator=generator
  )
  x = torch.randn(batch_size, seq_len, config.in_channels, generator=generator)
  ref_latents = torch.randn(
    batch_size, seq_len, config.ref_in_channels, generator=generator
  )
  t = torch.rand(batch_size, generator=generator)
  position_ids = torch.stack(
    [
      torch.zeros(batch_size, seq_len, dtype=torch.long),
      torch.arange(seq_len).view(1, -1).expand(batch_size, -1),
      IMAGE_POSITION_OFFSET + torch.arange(seq_len).view(1, -1).expand(batch_size, -1),
    ],
    dim=-1,
  )
  # Left-padded layout: pad, text, reference, image tokens.
  indicator = torch.full((batch_size, seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
  indicator[:, 1:3] = LLM_TOKEN_INDICATOR
  indicator[:, 3:4] = INPUT_IMAGE_LATENT_INDICATOR
  indicator[:, 4:] = OUTPUT_IMAGE_INDICATOR
  segment_ids = torch.full((batch_size, seq_len), SEQUENCE_PADDING_INDICATOR, dtype=torch.long)
  segment_ids[:, 1:] = 1
  return {
    "llm_features": llm_features,
    "x": x,
    "ref_latents": ref_latents,
    "t": t,
    "position_ids": position_ids,
    "segment_ids": segment_ids,
    "indicator": indicator,
  }


def _precompute_llm_cond(
  transformer: Ideogram4_6Transformer, llm_features: torch.Tensor, indicator: torch.Tensor
) -> torch.Tensor:
  """Mirror the pipeline's pre-loop computation of the step-constant conditioning."""
  param_dtype = transformer.input_proj.weight.dtype
  llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(param_dtype).unsqueeze(-1)
  cond = llm_features.to(param_dtype) * llm_token_mask
  cond = transformer.llm_cond_norm(cond)
  return transformer.llm_cond_proj(cond) * llm_token_mask


# W1: Qwen3-VL over [0:cond_len] only, zero-padded back, matches the full-sequence run.
def test_w1_truncated_llm_encode_matches_full(pipe):
  inputs = pipe._build_inputs([_CAPTION], [[]], height=64, width=64)
  cond_len = inputs["cond_len"]
  assert cond_len < inputs["token_ids"].shape[1]

  full = pipe._encode_text(
    inputs["token_ids"],
    inputs["text_position_ids"],
    inputs["indicator"],
    cond_len=cond_len,
    truncate_llm_encode=False,
    single_stack_reshape=False,
  )
  truncated = pipe._encode_text(
    inputs["token_ids"],
    inputs["text_position_ids"],
    inputs["indicator"],
    cond_len=cond_len,
    truncate_llm_encode=True,
    single_stack_reshape=False,
  )
  assert truncated.shape == full.shape
  # Shorter matmuls reorder float sums, so allow a few float32 ULPs (measured 3e-8).
  assert (truncated - full).abs().max().item() <= 1e-6


# W2: precomputed llm_cond_norm + llm_cond_proj matches computing it in forward.
def test_w2_precomputed_llm_cond_matches():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)

  with torch.no_grad():
    expected = transformer(**inputs)
    precomputed = _precompute_llm_cond(
      transformer, inputs["llm_features"], inputs["indicator"]
    )
    actual = transformer(**inputs, precomputed_llm_cond=precomputed)
  assert torch.equal(actual, expected)


# W3: precomputed rotary cos/sin (float32 angles, cast once) matches in-forward computation.
def test_w3_precomputed_rotary_matches():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)

  with torch.no_grad():
    expected = transformer(**inputs)
    cos, sin = transformer.rotary_emb(inputs["position_ids"])
    # The rotary table stays float32; only the cached cos/sin are cast to param dtype.
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    actual = transformer(
      **inputs, cos=cos.to(torch.float32), sin=sin.to(torch.float32)
    )
  assert torch.equal(actual, expected)


def test_w2_w3_together_match():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)

  with torch.no_grad():
    expected = transformer(**inputs)
    precomputed = _precompute_llm_cond(
      transformer, inputs["llm_features"], inputs["indicator"]
    )
    cos, sin = transformer.rotary_emb(inputs["position_ids"])
    actual = transformer(
      **inputs, precomputed_llm_cond=precomputed, cos=cos, sin=sin
    )
  assert torch.equal(actual, expected)


# W4: attn_mask=None when batch size is 1 and all segment ids are equal, verified
# from the tensor values; otherwise the block-diagonal mask is still built.
def test_w4_uniform_mask_elision_matches():
  # Single uniform sample: attention with and without the explicit all-True mask.
  torch.manual_seed(0)
  attention = Ideogram4_6Attention(hidden_size=32, num_heads=4).eval()
  seq_len = 6
  x = torch.randn(1, seq_len, 32)
  cos, sin = torch.randn(1, seq_len, 8), torch.randn(1, seq_len, 8)
  uniform = torch.ones(1, seq_len, dtype=torch.long)
  with torch.no_grad():
    masked = attention(x, uniform, cos, sin, elide_uniform_attn_mask=False)
    elided = attention(x, uniform, cos, sin, elide_uniform_attn_mask=True)
  assert (elided - masked).abs().max().item() <= 1e-6


def test_w4_forward_gate_keeps_mask_for_padded_and_batched(pipe):
  # The uniform check lives in Transformer.forward (one host sync per forward). For a
  # padded batch of two prompts it must keep the mask, so the flag changes nothing.
  torch.manual_seed(0)
  inputs = pipe._build_inputs(
    [_CAPTION, _CAPTION + " with more words"], [[], []], height=64, width=64
  )
  transformer = pipe.conditional_transformer
  batch, total_len = inputs["token_ids"].shape
  llm = pipe._encode_text(
    inputs["token_ids"], inputs["text_position_ids"], inputs["indicator"]
  )
  kwargs: dict[str, Any] = dict(
    llm_features=llm,
    x=torch.randn(batch, total_len, 128),
    ref_latents=inputs["ref_latents"],
    t=torch.full((batch,), 0.5),
    position_ids=inputs["position_ids"],
    segment_ids=inputs["segment_ids"],
    indicator=inputs["indicator"],
  )
  with torch.no_grad():
    masked = transformer(**kwargs, elide_uniform_attn_mask=False)
    gated = transformer(**kwargs, elide_uniform_attn_mask=True)
  assert (gated - masked).abs().max().item() <= 1e-5


# W6: the vectorised timestep schedule is bit-identical to the per-step .item() values.
def test_w6_vectorized_schedule_matches_per_step_items():
  schedule = get_schedule_for_resolution((64, 64), known_mean=1.25, std=2.25, alpha=0.25)
  step_intervals = make_step_intervals(12)
  vectorized = schedule(step_intervals)
  for i in range(step_intervals.shape[0]):
    per_step = float(schedule(step_intervals[i].unsqueeze(0)).item())
    assert vectorized[i].item() == per_step
    assert vectorized[i].dtype == torch.float32
  # The per-step delta used in the Euler update is bit-identical too: the old path
  # subtracts Python floats but the float32 tensor op casts the scalar to float32,
  # which equals the float32 subtraction of the two schedule values.
  torch.manual_seed(0)
  v = torch.randn(4, 8)
  for i in range(12):
    old_delta = float(schedule(step_intervals[i].unsqueeze(0)).item()) - float(
      schedule(step_intervals[i + 1].unsqueeze(0)).item()
    )
    new_delta = vectorized[i] - vectorized[i + 1]
    assert torch.equal(v * new_delta, v * old_delta)


# W7: stack(dim=-1).reshape equals the permute+reshape, element for element.
def test_w7_single_stack_reshape_matches_permute_reshape():
  torch.manual_seed(0)
  num_taps, batch, seq_len, hidden = len(QWEN3_VL_ACTIVATION_LAYERS), 2, 5, 8
  # selected[i] is (B, L, H) like the tapped hidden states.
  selected = [torch.randn(batch, seq_len, hidden) for _ in range(num_taps)]
  fast = torch.stack(selected, dim=-1).reshape(batch, seq_len, -1)
  old = torch.stack(selected, dim=0).permute(1, 2, 3, 0).reshape(batch, seq_len, -1)
  assert torch.equal(fast, old)


# End to end: each flag off must reproduce the default (all flags on) output exactly.
@pytest.mark.parametrize("flag", ALL_FLAGS)
def test_each_flag_off_matches_default_output(pipe, flag):
  default = _generate(pipe)
  old_path = _generate(pipe, **{flag: False})
  assert _max_pixel_diff(old_path, default) <= 1


def test_all_flags_off_together_match_default(pipe):
  default = _generate(pipe)
  old_path = _generate(pipe, **{flag: False for flag in ALL_FLAGS})
  assert _max_pixel_diff(old_path, default) <= 1


def test_flags_are_keyword_only_and_default_to_the_fast_path():
  import inspect

  parameters = inspect.signature(Ideogram4_6Pipeline.__call__).parameters
  for flag in ALL_FLAGS:
    param = parameters[flag]
    assert param.kind == inspect.Parameter.KEYWORD_ONLY
    assert param.default is True


# output_start: final_layer on the sliced tail equals the tail of the full output.
def test_output_start_matches_tail():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)
  start = 3
  with torch.no_grad():
    full = transformer(**inputs)
    tail = transformer(**inputs, output_start=start)
  assert tail.shape[1] == full.shape[1] - start
  assert (tail - full[:, start:]).abs().max().item() <= 1e-6


# Row-gathered llm_cond (only LLM-token rows) matches the full masked computation.
def test_gathered_llm_cond_matches_full():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)
  with torch.no_grad():
    expected = _precompute_llm_cond(
      transformer, inputs["llm_features"], inputs["indicator"]
    )
    rows = (inputs["indicator"] == LLM_TOKEN_INDICATOR).nonzero(as_tuple=True)
    got = torch.zeros_like(expected)
    feats = inputs["llm_features"].to(expected.dtype)[rows]
    got[rows] = transformer.llm_cond_proj(transformer.llm_cond_norm(feats))
  assert (got - expected).abs().max().item() <= 1e-6


# fuse_swiglu: one w13 GEMM matches separate w1/w3, and toggling back restores the original path.
def test_fused_swiglu_matches_and_toggles():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)
  with torch.no_grad():
    expected = transformer(**inputs)
    transformer.set_fused_swiglu(True)
    fused = transformer(**inputs)
    transformer.set_fused_swiglu(False)
    off = transformer(**inputs)
  assert (fused - expected).abs().max().item() <= 1e-5
  assert torch.equal(off, expected)


# fp8_fused_mlp: fused W8A8 SwiGLU stays close to bf16 on the tiny model (lossy) and toggles off exactly.
def test_fp8_fused_mlp_close_and_toggles():
  torch.manual_seed(0)
  config = _tiny_transformer_config()
  transformer = Ideogram4_6Transformer(config).eval()
  inputs = _random_transformer_inputs(config)
  with torch.no_grad():
    expected = transformer(**inputs)
    transformer.set_fp8_fused_mlp(True)
    fused = transformer(**inputs)
    transformer.set_fp8_fused_mlp(False)
    off = transformer(**inputs)
  rel = ((fused - expected).norm() / expected.norm()).item()
  assert rel < 0.3
  assert torch.equal(off, expected)
