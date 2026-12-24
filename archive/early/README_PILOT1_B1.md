# Pilot-1 B1 patch

Adds the first learned predictive-architecture benchmark after the exact Pilot-0 layer.

This patch does not modify Pilot-0, Sandbox-M0, or theory v1.5.

Files:

- `preregistration/Pilot-1 — B1 Predictive Architecture Benchmark.md`
- `pilot-1/code/pilot1_b1.py`
- `pilot-1/code/test_b1.py`
- `pilot-1/code/run_b1.py`
- `requirements-pilot1.txt`
- `pilot1_b1_pre_run_manifest.json`

The official runner writes `pilot-1/results/pilot1_b1_results.json` only after the pre-run commit/tag.

PyTorch is required. The benchmark uses deterministic CPU algorithms and fixed seeds, but floating-point results need not be bit-identical across BLAS/PyTorch builds. Scientific status depends on the preregistered rank-separation rule, not exact decimal equality.
