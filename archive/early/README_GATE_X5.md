# Gate X5 — non-unique / redundant predictive-support attack

Additive pre-run patch for an `ipvp` repository frozen at or after tag `pilot0-x4-v1`.

## Purpose

X4 preserved the full minimal predictive-support family. X5 checks the standard multiple-Markov-boundary failure mode caused by exact deterministic redundancy.

Expected confirmatory result:

```text
Gate X5: EXPOSED
  predictive supports: ((0, 1), (0, 3), (1, 2), (2, 3))
  two_passive_redundant_copies               any=0 all=0 recurrent=0
  one_recurrent_one_passive_redundant_copy   any=1 all=0 recurrent=1
  two_recurrent_redundant_copies             any=1 all=0 recurrent=2
```

`EXPOSED` means the adversarial control succeeded: equivalent minimal predictive supports can carry different recurrence profiles, so selecting one support or reducing the family by `ANY`/`ALL` is not justified.

## Files

- `preregistration/Pilot-0 — Amendment X5.md`
- `pilot-0/code/gate_x5_exact.py`
- `pilot-0/code/test_gate_x5.py`
- `pilot-0/code/run_gate_x5.py`
- `pilot0_gate_x5_pre_run_manifest.json`

## Required workflow

1. Unzip into repository.
2. Inspect `git status`.
3. Commit/tag this pre-run patch **before execution**.
4. Run the full regression including `test_gate_x5.py`.
5. Run `python3 run_gate_x5.py`.
6. Commit/tag the generated results separately.

No earlier files are overwritten by this patch.
