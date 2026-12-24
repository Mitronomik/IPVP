# Gate X6 — XOR / synergistic predictive-support control

Additive **pre-run** patch for an `ipvp` repository frozen at or after `pilot0-x5-v1`.

## Purpose

Test whether the X4/X5 exact minimal predictive-support machinery preserves a purely joint XOR dependency:

- each predictive component alone has zero information about the target;
- the pair has exactly 1 bit;
- an irrelevant physical bit is excluded;
- the same synergistic support can have one-way or reciprocal internal dynamics.

This is a standard synergy/PID control, not a new synergy measure.

## Expected confirmatory result

```text
Gate X6: PASS
  predictive supports: ((0, 1),)
  I(X1;F|C):      0.000000000000000 bits
  I(X2;F|C):      0.000000000000000 bits
  I((X1,X2);F|C): 1.000000000000000 bits
  naive marginal selector: ()
```

## Required workflow

1. Unzip into repository.
2. Inspect `git status`.
3. Commit/tag this pre-run patch **before execution**.
4. Run the complete regression including `test_gate_x6.py`.
5. Run `python3 run_gate_x6.py`.
6. Commit/tag the generated result separately.

No earlier files are overwritten.
