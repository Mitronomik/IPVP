# Pilot-1 B2 — anchored predictive-dynamics benchmark

Additive preregistration patch after B1. B2 reuses the frozen P1 environment, model seeds, training protocol, implementation-level physical units, and single-unit perturbation magnitude from B1.

B2 does **not** add a theory coordinate. It asks whether the model's own predictive state evolves consistently with the exact Bayesian filter, both on natural hidden states and after the already-anchored single-unit perturbations.

Run only after committing the preregistration snapshot.
