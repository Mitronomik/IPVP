# ИПВП Pilot-0 exact gates K/D/C/P

Reference implementation of the first exact finite-state gates from **Sandbox-M0**.

## Scope

Implemented now:

- exact rational generator for `P0`, `P1`, `PR`, `KI`, `KC`;
- Gate **K** — exact matrix fixtures + stochastic-row checks;
- Gate **D** — exact `D_K` detector + mortality-wrapper and appendage controls;
- Gate **C** — exact inert/explicit-coin external equivalence;
- Gate **P** — exact controlled predictive morph under `do(A_{t:t+H-1}=U)` for `H={1,2,4}` and diagnostic `J_H^Z`.

Not implemented in this tranche: Gates S/R/F, joint bisimulation `C*`, viability profile, DIB, GRU/RNN.

## Exactness

All kernels and probability-distribution comparisons use Python `fractions.Fraction`. No Monte Carlo is used. `J_H^Z` is reported in floating-point bits only after an exact conditional-independence test has been performed.

## Run

```bash
python run_gates.py
python -m unittest -v test_pilot0.py
```

`run_gates.py` writes `pilot0_gate_results.json`.
