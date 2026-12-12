# AGENTS.md

Guidance for AI agents working in this repository.

## What this repo is

A fork-like copy of the Ideogram-4.6-dev inference package, with optimisation flags added.
It is not the upstream project. Upstream lives at https://github.com/ideogram-oss/ideogram4.6 (Apache 2.0).

## Rules

1. **Do not describe the project as "HLD" or "LLD".** The docs are `docs/design.md` (goal, levers, policy) and `docs/architecture.md` (source-verified architecture).
2. **The goal is speed on a consumer GPU.** Losslessness is not a requirement. A lossy flag is in scope if it is measured and reported. Do not add a gate that rejects lossy flags.
3. **Measured hardware is an RTX PRO 6000, not an RTX 5090.** The 5090 is the target. Say which card a number came from, every time.
4. **Lossless and lossy are measured labels.** "Lossless" means max pixel diff 0. Do not call a flag lossless without that measurement.
5. **Defaults.** All seven flags are on in code. Do not change defaults without an explicit instruction.
6. **Src is upstream code.** Files under `src/ideogram4/` come from upstream. Keep the Apache 2.0 notice and NOTICE file intact. Do not strip headers.
7. **No secrets.** Job logs contain HF job IDs, not tokens. Never commit `HF_TOKEN` or any key.
8. **Git.** Commit author is OnePunchMonk. Do not add AI co-author trailers or session links. Do not commit or push without approval.

## Where things are

| Need | File |
|---|---|
| Flag implementations | `src/ideogram4/pipeline_ideogram4_6.py`, `src/ideogram4/modeling_ideogram4_6.py` |
| Equality tests | `tests/test_fast_path_flags.py` |
| Benchmarks | `bench/bench.py`, `bench/bench_fidelity.py`, `bench/qualitative.py`, `bench/eval_detailed.py` |
| Charts | `bench/make_charts.py`, `bench/make_qualitative_grid.py`, `bench/make_lossy_crops.py`, `bench/make_eval_grid.py` |
| Results | `docs/RESULTS_QUANT.md`, `docs/RESULTS_QUAL.md`, `results/` |

## Before changing numbers

- Re-run the relevant test or job. Do not carry numbers forward from memory.
- Check the hardware line of the result.
- Update `docs/RESULTS_QUANT.md` or `docs/RESULTS_QUAL.md` and the README table together.

## Running tests

Run only `tests/test_fast_path_flags.py`. Do not run the full suite locally. GPU runs go to HF Jobs, not the local machine.
