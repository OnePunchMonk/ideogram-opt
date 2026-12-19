import torch
from ideogram4.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer


def _inputs(cfg, L=8):
  g = torch.Generator().manual_seed(0)
  return dict(
    llm_features=torch.randn(1, L, cfg.llm_features_dim, generator=g),
    x=torch.randn(1, L, cfg.in_channels, generator=g),
    ref_latents=torch.zeros(1, L, cfg.ref_in_channels),
    t=torch.tensor([0.5]),
    position_ids=torch.zeros(1, L, 3, dtype=torch.long),
    segment_ids=torch.zeros(1, L, dtype=torch.long),
    indicator=torch.ones(1, L, dtype=torch.long),
  )


def _model():
  cfg = Ideogram4_6Config(emb_dim=64, num_layers=4, num_heads=2, intermediate_size=96,
                          adanln_dim=16, llm_features_dim=32, ref_in_channels=8,
                          mrope_section=(4, 2, 2))
  torch.manual_seed(0)
  return cfg, Ideogram4_6Transformer(cfg).eval()


def test_identity_schedule_matches_default():
  cfg, m = _model()
  inp = _inputs(cfg)
  with torch.no_grad():
    a = m(**inp)
    m.layer_schedule = [0, 1, 2, 3]
    b = m(**inp)
  assert torch.equal(a, b)


def test_loop_schedule_changes_output():
  cfg, m = _model()
  inp = _inputs(cfg)
  with torch.no_grad():
    a = m(**inp)
    m.layer_schedule = [0, 1, 2, 1, 2, 3]
    b = m(**inp)
  assert not torch.equal(a, b)
