"""Ideogram 4.6 dev transformer backbone.

The transformer consumes Qwen3-VL embeddings, latent encoded reference images, and
flow-matching noise tokens to produce velocity predictions on image latents.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ideogram4.constants import (
  INPUT_IMAGE_LATENT_INDICATOR,
  LLM_TOKEN_INDICATOR,
  OUTPUT_IMAGE_INDICATOR,
  QWEN3_VL_ACTIVATION_LAYERS,
)
from ideogram4.quantized_loading import (
  dynamic_fp8_linear,
  prepare_dynamic_fp8_linear,
)


@dataclass
class Ideogram4_6Config:
  emb_dim: int = 4608
  num_layers: int = 34
  num_heads: int = 18
  intermediate_size: int = 12288
  adanln_dim: int = 512

  # Latent dimension after patchification: ae_channels (32) * patch_size**2 (4) = 128.
  in_channels: int = 128

  ref_in_channels: int = 512

  # Hidden size of Qwen3-VL-8B-Instruct multiplied by the number of layers we extract
  # Qwen3-VL hidden size = 4096
  llm_features_dim: int = 4096 * len(QWEN3_VL_ACTIVATION_LAYERS)

  rope_theta: int = 5_000_000
  mrope_section: tuple[int, ...] = (24, 20, 20)

  norm_eps: float = 1e-5


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
  half = x.shape[-1] // 2
  x1 = x[..., :half]
  x2 = x[..., half:]
  return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(
  q: torch.Tensor,
  k: torch.Tensor,
  cos: torch.Tensor,
  sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
  # q, k: (B, num_heads, L, head_dim); cos/sin: (B, L, head_dim).
  cos = cos.unsqueeze(1)
  sin = sin.unsqueeze(1)
  q_embed = (q * cos) + (_rotate_half(q) * sin)
  k_embed = (k * cos) + (_rotate_half(k) * sin)
  return q_embed, k_embed


class Ideogram4_6MRoPE(nn.Module):
  inv_freq: torch.Tensor

  def __init__(
    self,
    head_dim: int,
    base: int,
    mrope_section: tuple[int, ...],
  ) -> None:
    super().__init__()
    inv_freq = 1.0 / (
      base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    self.register_buffer("inv_freq", inv_freq, persistent=False)
    self.mrope_section = tuple(mrope_section)
    self.head_dim = head_dim

  @torch.no_grad()
  def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # position_ids: (B, L, 3) of int.
    assert position_ids.ndim == 3 and position_ids.shape[-1] == 3
    batch_size, seq_len, _ = position_ids.shape

    # (3, B, inv_freq_size, L)
    pos = position_ids.permute(2, 0, 1).to(dtype=torch.float32)  # type: ignore[arg-type]
    inv_freq = self.inv_freq.to(dtype=torch.float32)[None, None, :, None].expand(
      3, batch_size, -1, 1
    )  # type: ignore[index]
    freqs = inv_freq @ pos.unsqueeze(2)
    freqs = freqs.transpose(2, 3)  # (3, B, L, inv_freq_size)

    # interleaved mrope: pull H freqs into idx 1 mod 3, W freqs into idx 2 mod 3.
    freqs_t = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
      length = self.mrope_section[axis] * 3
      idx = torch.arange(offset, length, 3, device=freqs_t.device)
      freqs_t[..., idx] = freqs[axis][..., idx]

    emb = torch.cat((freqs_t, freqs_t), dim=-1)
    return emb.cos(), emb.sin()


class Ideogram4_6RMSNorm(nn.Module):
  def __init__(self, dim: int, eps: float = 1e-6) -> None:
    super().__init__()
    self.weight = nn.Parameter(torch.ones(dim))
    self.eps = eps

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, self.weight.shape, self.weight, self.eps)


def _resolve_sdpa_backends(
  sdpa_backend: "str | bool",
) -> Optional[list[SDPBackend]]:
  """Map the ``sdpa_backend`` flag to an allow-list of SDPA backends.

  ``False``/``None``/``"auto"`` returns None, meaning no ``sdpa_kernel``
  restriction: PyTorch dispatches exactly as before. ``"cudnn"`` and
  ``"flash"`` force ``SDPBackend.CUDNN_ATTENTION`` / ``SDPBackend.FLASH_ATTENTION``.
  """
  if sdpa_backend is False or sdpa_backend is None or sdpa_backend == "auto":
    return None
  if sdpa_backend == "cudnn":
    return [SDPBackend.CUDNN_ATTENTION]
  if sdpa_backend == "flash":
    return [SDPBackend.FLASH_ATTENTION]
  raise ValueError(
    f"sdpa_backend must be False, 'auto', 'cudnn' or 'flash', got {sdpa_backend!r}"
  )


class Ideogram4_6Attention(nn.Module):
  def __init__(self, hidden_size: int, num_heads: int, eps: float = 1e-5) -> None:
    super().__init__()
    assert hidden_size % num_heads == 0
    self.hidden_size = hidden_size
    self.num_heads = num_heads
    self.head_dim = hidden_size // num_heads

    self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
    self.norm_q = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
    self.norm_k = Ideogram4_6RMSNorm(self.head_dim, eps=eps)
    self.o = nn.Linear(hidden_size, hidden_size, bias=False)

  def forward(
    self,
    x: torch.Tensor,
    segment_ids: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    elide_uniform_attn_mask: bool = True,
    sdpa_backends: Optional[list[SDPBackend]] = None,
    fp8_linear: bool = False,
  ) -> torch.Tensor:
    batch_size, seq_len, _ = x.shape

    qkv = dynamic_fp8_linear(self.qkv, x) if fp8_linear else self.qkv(x)
    qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
    q, k, v = qkv.unbind(dim=2)

    q = self.norm_q(q)
    k = self.norm_k(k)

    # SDPA expects (B, num_heads, L, head_dim).
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)

    q, k = _apply_rotary_pos_emb(q, k, cos, sin)

    # Block-diagonal mask from segment ids: (B, 1, L, L), True = attend.
    # With a single sample and no padding every segment id is equal, so the mask
    # would be all-True and SDPA can run without one. Checked from the values.
    # ``elide_uniform_attn_mask`` is decided once per forward (see Transformer.forward).
    if elide_uniform_attn_mask:
      attn_mask = None
    else:
      attn_mask = (segment_ids.unsqueeze(2) == segment_ids.unsqueeze(1)).unsqueeze(1)

    # sdpa_backends is None on the default path: no context manager is entered
    # and SDPA dispatches exactly as before.
    if sdpa_backends is None:
      out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    else:
      with sdpa_kernel(sdpa_backends):
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    out = out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
    return dynamic_fp8_linear(self.o, out) if fp8_linear else self.o(out)


_FP8_MAX = 448.0


def _fp8_quant_rowwise(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  xf = x.float()
  scale = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12) / _FP8_MAX
  return (xf / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn), scale


_fp8_quant_compiled = None


def _fp8_mm(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
  """Rowwise W8A8 matmul x @ w.T. Fused-quant + fast accum on CUDA; dequant fallback elsewhere."""
  global _fp8_quant_compiled
  if x.device.type == "cuda" and hasattr(torch, "_scaled_mm"):
    if _fp8_quant_compiled is None:
      _fp8_quant_compiled = torch.compile(_fp8_quant_rowwise)
    xq, xs = _fp8_quant_compiled(x)
    out = torch._scaled_mm(
      xq, w_fp8.t(), scale_a=xs, scale_b=w_scale.unsqueeze(0),
      out_dtype=x.dtype, use_fast_accum=True,
    )
    return out[0] if isinstance(out, tuple) else out
  xq, xs = _fp8_quant_rowwise(x)
  return F.linear((xq.float() * xs).to(x.dtype), (w_fp8.float() * w_scale.unsqueeze(1)).to(x.dtype))


class Ideogram4_6MLP(nn.Module):
  def __init__(self, dim: int, hidden_dim: int) -> None:
    super().__init__()
    self.w1 = nn.Linear(dim, hidden_dim, bias=False)
    self.w2 = nn.Linear(hidden_dim, dim, bias=False)
    self.w3 = nn.Linear(dim, hidden_dim, bias=False)
    self.fused = False  # set by Ideogram4_6Transformer.set_fused_swiglu
    self.fp8_fused = False  # set by Ideogram4_6Transformer.set_fp8_fused_mlp

  def fuse(self) -> None:
    """Re-point w1.weight / w3.weight at views of one (2H, D) tensor (no extra memory)."""
    if getattr(self, "_w13", None) is not None:
      return
    w13 = torch.cat([self.w1.weight.data, self.w3.weight.data], dim=0)
    self.w1.weight.data = w13[: self.w1.out_features]
    self.w3.weight.data = w13[self.w1.out_features :]
    self._w13 = w13

  def prepare_fp8_fused(self) -> None:
    """Cache the FP8 weights as one (2H, D) ``w13`` plus ``w2``. Idempotent."""
    if getattr(self, "_fp8_w13", None) is not None:
      return
    for lin in (self.w1, self.w2, self.w3):
      prepare_dynamic_fp8_linear(lin)
    self._fp8_w13 = torch.cat([self.w1._fp8_weight, self.w3._fp8_weight])
    self._fp8_s13 = torch.cat([self.w1._fp8_weight_scale, self.w3._fp8_weight_scale])
    # The per-linear buffers are no longer needed by this path; drop them to keep memory flat.
    del self.w1._fp8_weight, self.w3._fp8_weight

  def _fp8_fused_forward(self, x: torch.Tensor) -> torch.Tensor:
    """W8A8 SwiGLU: one quantise + one w13 GEMM, one quantise + one w2 GEMM."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    h = _fp8_mm(x2, self._fp8_w13, self._fp8_s13)
    h1, h3 = h.chunk(2, dim=-1)
    out = _fp8_mm(F.silu(h1) * h3, self.w2._fp8_weight, self.w2._fp8_weight_scale)
    return out.reshape(*shape[:-1], out.shape[-1])

  def forward(self, x: torch.Tensor, *, fp8_linear: bool = False) -> torch.Tensor:
    if self.fp8_fused:
      return self._fp8_fused_forward(x)
    if self.fused and not fp8_linear:
      h1, h3 = F.linear(x, self._w13).chunk(2, dim=-1)
      return self.w2(F.silu(h1) * h3)
    if fp8_linear:
      w1 = dynamic_fp8_linear(self.w1, x)
      w3 = dynamic_fp8_linear(self.w3, x)
      return dynamic_fp8_linear(self.w2, F.silu(w1) * w3)
    return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Ideogram4_6TransformerBlock(nn.Module):
  def __init__(
    self,
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    norm_eps: float,
    adanln_dim: int,
  ) -> None:
    super().__init__()
    self.attention = Ideogram4_6Attention(hidden_size, num_heads, eps=1e-5)
    self.feed_forward = Ideogram4_6MLP(hidden_size, intermediate_size)

    self.attention_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.ffn_norm1 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.attention_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)
    self.ffn_norm2 = Ideogram4_6RMSNorm(hidden_size, eps=norm_eps)

    self.adaln_modulation = nn.Linear(adanln_dim, 4 * hidden_size, bias=True)

  def forward(
    self,
    x: torch.Tensor,
    segment_ids: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    adaln_input: torch.Tensor,
    *,
    elide_uniform_attn_mask: bool = True,
    sdpa_backends: Optional[list[SDPBackend]] = None,
    fp8_linear: bool = False,
  ) -> torch.Tensor:
    mod = self.adaln_modulation(adaln_input)
    scale_msa, gate_msa, scale_mlp, gate_mlp = mod.chunk(4, dim=-1)
    gate_msa = torch.tanh(gate_msa)
    gate_mlp = torch.tanh(gate_mlp)
    scale_msa = 1.0 + scale_msa
    scale_mlp = 1.0 + scale_mlp

    attn_out = self.attention(
      self.attention_norm1(x) * scale_msa,
      segment_ids=segment_ids,
      cos=cos,
      sin=sin,
      elide_uniform_attn_mask=elide_uniform_attn_mask,
      sdpa_backends=sdpa_backends,
      fp8_linear=fp8_linear,
    )
    x = x + gate_msa * self.attention_norm2(attn_out)
    x = x + gate_mlp * self.ffn_norm2(
      self.feed_forward(self.ffn_norm1(x) * scale_mlp, fp8_linear=fp8_linear)
    )
    return x

  def prepare_fp8_linears(self) -> None:
    """Prepare only QKV/O and the three SwiGLU projections for W8A8."""
    for linear in (
      self.attention.qkv,
      self.attention.o,
      self.feed_forward.w1,
      self.feed_forward.w2,
      self.feed_forward.w3,
    ):
      prepare_dynamic_fp8_linear(linear)


def _sinusoidal_embedding(
  t: torch.Tensor, dim: int, scale: float = 1e4
) -> torch.Tensor:
  t = t.to(torch.float32)
  half = dim // 2
  freq = math.log(scale) / (half - 1)
  freq = torch.exp(torch.arange(half, dtype=torch.float32, device=t.device) * -freq)  # type: ignore[assignment]
  emb = t.unsqueeze(-1) * freq
  emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
  if dim % 2 == 1:
    emb = F.pad(emb, (0, 1))
  return emb


class Ideogram4_6EmbedScalar(nn.Module):
  def __init__(self, dim: int, input_range: tuple[float, float]) -> None:
    super().__init__()
    self.dim = dim
    self.range_min, self.range_max = input_range
    assert self.range_max > self.range_min
    self.mlp_in = nn.Linear(dim, dim, bias=True)
    self.mlp_out = nn.Linear(dim, dim, bias=True)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # x is shape (..., 1) or (...,) holding a scalar per token.
    x = x.to(torch.float32)
    scaled = 1e4 * (x - self.range_min) / (self.range_max - self.range_min)
    emb = _sinusoidal_embedding(scaled, self.dim)
    emb = emb.to(
      getattr(self.mlp_in, "compute_dtype", None) or self.mlp_in.weight.dtype
    )
    emb = F.silu(self.mlp_in(emb))
    return self.mlp_out(emb)


class Ideogram4_6FinalLayer(nn.Module):
  def __init__(self, hidden_size: int, out_channels: int, adanln_dim: int) -> None:
    super().__init__()
    self.norm_final = nn.LayerNorm(hidden_size, eps=1e-6, elementwise_affine=False)
    self.linear = nn.Linear(hidden_size, out_channels, bias=True)
    self.adaln_modulation = nn.Linear(adanln_dim, hidden_size, bias=True)

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    scale = 1.0 + self.adaln_modulation(F.silu(c))
    return self.linear(self.norm_final(x) * scale)


class Ideogram4_6Transformer(nn.Module):
  """Ideogram 4.6 dev flow-matching transformer with reference image conditioning.

  Three token types share one packed sequence, each masked to its own positions,
  projected to ``emb_dim`` and summed: LLM tokens, output image (noise) tokens, and
  reference image latent tokens.
  """

  def __init__(self, config: Ideogram4_6Config) -> None:
    super().__init__()
    self.config = config

    head_dim = config.emb_dim // config.num_heads

    self.input_proj = nn.Linear(config.in_channels, config.emb_dim, bias=True)
    self.ref_latent_proj = nn.Linear(config.ref_in_channels, config.emb_dim, bias=True)
    self.llm_cond_norm = Ideogram4_6RMSNorm(config.llm_features_dim, eps=1e-6)
    self.llm_cond_proj = nn.Linear(config.llm_features_dim, config.emb_dim, bias=True)
    self.t_embedding = Ideogram4_6EmbedScalar(config.emb_dim, input_range=(0.0, 1.0))
    self.adaln_proj = nn.Linear(config.emb_dim, config.adanln_dim, bias=True)

    self.embed_image_indicator = nn.Embedding(2, config.emb_dim)
    self.reference_latent_indicator = nn.Embedding(2, config.emb_dim)

    self.rotary_emb = Ideogram4_6MRoPE(
      head_dim=head_dim,
      base=config.rope_theta,
      mrope_section=config.mrope_section,
    )

    self.layers = nn.ModuleList(
      [
        Ideogram4_6TransformerBlock(
          hidden_size=config.emb_dim,
          intermediate_size=config.intermediate_size,
          num_heads=config.num_heads,
          norm_eps=config.norm_eps,
          adanln_dim=config.adanln_dim,
        )
        for _ in range(config.num_layers)
      ]
    )

    self.final_layer = Ideogram4_6FinalLayer(
      hidden_size=config.emb_dim,
      out_channels=config.in_channels,
      adanln_dim=config.adanln_dim,
    )

    # Experimental depth recurrence: an ordered list of layer indices to run
    # (repeats allowed, so a block can be looped with shared weights). None runs
    # each layer once in order, which is the original model.
    self.layer_schedule: Optional[list[int]] = None

  @property
  def device(self) -> torch.device:
    return next(self.parameters()).device

  def forward(
    self,
    *,
    llm_features: torch.Tensor,
    x: torch.Tensor,
    ref_latents: torch.Tensor,
    t: torch.Tensor,
    position_ids: torch.Tensor,
    segment_ids: torch.Tensor,
    indicator: torch.Tensor,
    precomputed_llm_cond: Optional[torch.Tensor] = None,
    cos: Optional[torch.Tensor] = None,
    sin: Optional[torch.Tensor] = None,
    elide_uniform_attn_mask: bool = True,
    uniform_segments: Optional[bool] = None,
    sdpa_backend: "str | bool" = False,
    fp8_linear: bool = False,
    output_start: int = 0,
  ) -> torch.Tensor:
    """Velocity prediction.

    Args:
      llm_features: (B, L, llm_features_dim) Qwen3-VL conditioning features.
      x: (B, L, in_channels) noise tokens.
      ref_latents: (B, L, ref_in_channels) reference image latents for img2img
        conditioning.
      t: (B,) or (B, L) flow-matching time in [0, 1].
      position_ids: (B, L, 3) (t, h, w) positions for MRoPE.
      segment_ids: (B, L) sample id within a packed batch.
      indicator: (B, L) per-token role: LLM_TOKEN_INDICATOR, OUTPUT_IMAGE_INDICATOR or
        INPUT_IMAGE_LATENT_INDICATOR.
      precomputed_llm_cond: optional precomputed
        ``llm_cond_proj(llm_cond_norm(llm_features * llm_token_mask)) * llm_token_mask``
        in the param dtype. Constant across sampling steps; when given, ``llm_features``
        is not normed/projected here. Behaviour is identical when absent.
      cos, sin: optional precomputed rotary embeddings for ``position_ids`` (computed in
        float32, then cast to the param dtype). When absent they are computed here.
      elide_uniform_attn_mask: when True, attention passes ``attn_mask=None`` to SDPA if
        the batch has a single sample and all segment ids are equal (checked from the
        tensor values).
      uniform_segments: optional precomputed value of that single-sample/all-equal
        check. When None (the default) the check runs here, with one host sync; when
        given, the value is used as-is. Lets callers that capture this forward in a
        CUDA graph move the device sync out of the capture. Behaviour is identical
        either way.
      sdpa_backend: False/"auto" leaves SDPA dispatch untouched; "cudnn"/"flash" force
        ``SDPBackend.CUDNN_ATTENTION``/``SDPBackend.FLASH_ATTENTION`` via
        ``torch.nn.attention.sdpa_kernel``. Note "flash" cannot run with a non-None
        ``attn_mask`` (combine it with ``elide_uniform_attn_mask`` on a uniform
        single-sample batch).
      fp8_linear: run the block QKV/O and SwiGLU linears as rowwise-dynamic W8A8
        FP8 matmuls (requires ``prepare_fp8_linears``); False (the default) keeps
        the original model-dtype linears.

      output_start: run ``final_layer`` only on positions ``[output_start:]`` and
        return just those (the sampler discards the leading conditioning positions).
        0 (the default) returns all L positions.

    Returns:
      (B, L - output_start, in_channels) velocity prediction in float32. Only the positions
      with ``indicator == OUTPUT_IMAGE_INDICATOR`` are meaningful.
    """
    batch_size, seq_len, in_channels = x.shape
    assert in_channels == self.config.in_channels

    param_dtype = (
      getattr(self.input_proj, "compute_dtype", None) or self.input_proj.weight.dtype
    )
    assert ref_latents.shape[-1] == self.config.ref_in_channels

    x = x.to(param_dtype)
    t = t.to(param_dtype)
    if precomputed_llm_cond is None:
      llm_features = llm_features.to(param_dtype)
    ref_latents = ref_latents.to(param_dtype)

    indicator = indicator.to(torch.long)
    llm_token_mask = (indicator == LLM_TOKEN_INDICATOR).to(x.dtype).unsqueeze(-1)
    output_image_mask = (indicator == OUTPUT_IMAGE_INDICATOR).to(x.dtype).unsqueeze(-1)
    ref_latent_mask = (
      (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(x.dtype).unsqueeze(-1)
    )

    if precomputed_llm_cond is None:
      llm_features = llm_features * llm_token_mask
    else:
      llm_features = precomputed_llm_cond
    x = x * output_image_mask
    ref_latents = ref_latents * ref_latent_mask

    x = self.input_proj(x) * output_image_mask
    ref_latents = self.ref_latent_proj(ref_latents) * ref_latent_mask

    # Keep shape (B, 1, ...) when t is per-sample so downstream adaln_modulation
    # projections don't pay for L identical copies.
    t_cond = self.t_embedding(t)
    if t.dim() == 1:
      t_cond = t_cond.unsqueeze(1)
    adaln_input = F.silu(self.adaln_proj(t_cond))

    if precomputed_llm_cond is None:
      llm_features = self.llm_cond_norm(llm_features)
      llm_features = self.llm_cond_proj(llm_features) * llm_token_mask

    h = x + llm_features + ref_latents

    image_indicator_embedding = self.embed_image_indicator(
      (indicator == OUTPUT_IMAGE_INDICATOR).to(torch.long)
    )
    h = h + image_indicator_embedding

    ref_latent_indicator_embedding = self.reference_latent_indicator(
      (indicator == INPUT_IMAGE_LATENT_INDICATOR).to(torch.long)
    )
    h = h + ref_latent_indicator_embedding

    if cos is None or sin is None:
      # Rotary angles are computed in float32 (see Ideogram4_6MRoPE) and only then
      # cast to the activation dtype.
      cos, sin = self.rotary_emb(position_ids)
    cos = cos.to(h.dtype)
    sin = sin.to(h.dtype)

    # One host sync per forward, not per layer: a single sample whose segment ids are
    # all equal has an all-True block mask, so SDPA can run without one. Callers may
    # pass the precomputed decision as ``uniform_segments`` (None keeps this check).
    if uniform_segments is None:
      uniform_segments = bool(
        elide_uniform_attn_mask
        and batch_size == 1
        and bool((segment_ids == segment_ids[0, 0]).all().item())
      )
    # Resolved once per forward; None means the default dispatch (no restriction).
    sdpa_backends = _resolve_sdpa_backends(sdpa_backend)
    for idx in self.layer_schedule or range(len(self.layers)):
      h = self.layers[idx](
        h,
        segment_ids=segment_ids,
        cos=cos,
        sin=sin,
        adaln_input=adaln_input,
        elide_uniform_attn_mask=uniform_segments,
        sdpa_backends=sdpa_backends,
        fp8_linear=fp8_linear,
      )

    if output_start:
      h = h[:, output_start:]
    out = self.final_layer(h, c=adaln_input)
    return out.to(torch.float32)

  def set_fp8_fused_mlp(self, enabled: bool) -> None:
    """Run each block's SwiGLU as fused-quant W8A8 (``w13`` + ``w2``). Lossy; flag-off path unchanged."""
    for layer in self.layers:
      if enabled:
        layer.feed_forward.prepare_fp8_fused()
      layer.feed_forward.fp8_fused = enabled

  def set_fused_swiglu(self, enabled: bool) -> None:
    """Run w1 and w3 as one GEMM (``w13``). Idempotent; flag-off path unchanged."""
    for layer in self.layers:
      if enabled:
        layer.feed_forward.fuse()
      layer.feed_forward.fused = enabled

  def prepare_fp8_linears(self) -> None:
    """Prepare DiT block linears for the optional dynamic W8A8 path."""
    for layer in self.layers:
      layer.prepare_fp8_linears()
