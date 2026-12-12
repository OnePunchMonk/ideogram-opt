# ideogram-opt

Inference optimisations for Ideogram-4.6-dev (`src/ideogram4`), with the design docs,
tests, benchmark scripts and measured results.

- `docs/design.md`: system view, optimisation levers, goal and fidelity policy, risks
- `docs/architecture.md`: source-verified transformer and sampler architecture (file:line refs)
- `docs/OPTIMISATIONS.md`: every flag, its quantitative prediction, measured result, and qualitative class
- `docs/diagrams/`: dataflow, optimisation map, transformer step, benchmark and fidelity charts (Excalidraw + PNG)
- `src/`: modified package. Every optimisation is a keyword flag on `Ideogram4_6Pipeline.__call__`, default on; pass `False` for the original path.
- `tests/test_fast_path_flags.py`: CPU equality tests (17 pass locally, Python 3.12, torch 2.15, transformers 5.27)
- `bench/`: HF Jobs scripts (`bench.py` A/B timing and profiling, `bench_fidelity.py` determinism and PSNR)
- `results/`: raw logs

Status: local repo, not committed, no remote. Lossy flags W1 and W4 change 35–60% of pixels (PSNR 37–41 dB) on the RTX PRO 6000, so they should stay off by default until the root cause is found. See `docs/OPTIMISATIONS.md`.
