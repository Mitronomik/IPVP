# Pilot-1 B3 — Temporal Recurrence Profile

This additive patch analyzes the recurrence branch independently of B1/B2 predictive readouts.

It reuses B1 models, seeds, implementation-unit anchor, physical ±0.25 probes, and fine/pairs factorization. Baseline and perturbed hidden states are propagated under the same future observations for T=1,2,4.

Primary output: complete seed × granularity × cut × direction × horizon absolute response profiles.

The T4/T1 retention ratio is diagnostic only and is never used instead of the absolute curves.

Run `test_b1.py test_b2.py test_b3.py`, then `run_b3.py`.
