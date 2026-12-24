# Pilot-0 — Amendment X3

## Status

**Pre-run additive amendment.** It does not modify v1.5, Sandbox-M0, or earlier Pilot-0 gates/results.

## Purpose

Gate X2 used a binary structural diagnostic:

- controlled predictive structure must be nontrivial on a declared physical block;
- every nontrivial physical bipartition of the same block must have positive reciprocal finite probe capacity at at least one preregistered horizon `T ∈ {1,2,4}`.

X3 tests whether the zero/nonzero part of this rule is stable to an arbitrarily weak but genuine bidirectional causal bridge across the X1 Frankenstein fault line.

No epsilon threshold will be introduced after the result.

## System

Internal state:

`Z=(H1,H2,L1,L2,L3,L4)`.

The **current-time controlled predictive joint** is held exactly equal to the frozen X1 Frankenstein product:

- `(H1,H2)` carries the S1 observation history;
- `(L1,…,L4)` is uniform and conditionally irrelevant to external future given history/current interface.

Thus X3 perturbs prospective internal causal coupling while holding current predictive content fixed.

For recurrence probing, external drive is fixed to `Y=0`. At `ε=0` the prospective internal dynamics is exactly X1:

- `H1'=0`
- `H2'=H1`
- `L1'=L2`
- `L2'=L3`
- `L3'=L4`
- `L4'=L1 xor L4`.

For `ε>0`, two independent Bernoulli(ε) bridge events are added per step:

1. LFSR → tape: if active, `H1'=L1` instead of `0`;
2. tape → LFSR: if active, `L1'=H2` instead of `L2`.

All other updates remain unchanged.

### Confirmatory bridge strength

`ε = 1/64`.

This value is frozen before the user's local confirmatory run.

## Exact probe criterion

The recurrence probe retains the frozen Pilot-0 conventions:

- uniform ensemble over all 64 internal microstates;
- one-microbit overwrite interventions;
- horizons `{1,2,4}`;
- no capacity threshold.

For a direction `A→B`, positivity is proven if there exists an allowed pair `set(i=0), set(i=1)`, `i∈A`, and a target bit `j∈B` whose exact target-trajectory rows differ. For a finite channel this is sufficient to prove capacity `>0`.

A cut passes X2's binary reciprocity rule only if both directions have such an exact witness at the **same** preregistered horizon.

## Separating-cut strength witness

For the original X1 fault line

`{H1,H2} | {L1,L2,L3,L4}`,

compare one-step intervention rows:

- tape→LFSR: `do(H2=0)` vs `do(H2=1)`;
- LFSR→tape: `do(L1=0)` vs `do(L1=1)`.

The preregistered exact prediction is

`TV_tape→LFSR = ε`

and

`TV_LFSR→tape = ε`.

The implementation additionally verifies this exact identity for `ε ∈ {1/4,1/16,1/64,1/256}`. These are algebraic sanity checks, not fitted thresholds.

## Preregistered expected result

At `ε=0`:

- predictive = true;
- all-cut probe irreducibility = false;
- X2 same-block diagnostic = false.

At `ε=1/64`:

- the predictive joint is unchanged exactly;
- every physical bipartition has positive reciprocal finite probe capacity at a preregistered horizon;
- X2 same-block diagnostic therefore becomes true;
- direct intervention-row distance across the original tape|LFSR fault line is only `1/64` in each direction.

If all predictions hold, Gate X3 status is **EXPOSED**.

`EXPOSED` means only:

> a binary `capacity > 0` all-cut criterion cannot by itself represent subject integrity or fault-line strength.

It does **not** mean:

- that weak coupling can never bind a subject;
- that a numerical consciousness threshold should be introduced;
- that IIT/Φ is adopted;
- that the Anchor Problem is solved.

## Prior-art status

The weakest-link/minimum-partition principle and sensitivity to weak bridges are established prior art in integrated-information approaches. X3 does not claim novelty for that idea. The project-specific use is adversarial: test whether the weaker zero/nonzero Pilot-0 subject gate fails before any psychophysical claim.

## Stop rule

If X3 is EXPOSED:

- X2 remains a passed implementation/control gate but is rejected as a sufficient subject-integrity criterion;
- do not add a post-hoc epsilon threshold;
- retain full cut profiles / intervention response structure for the next construction;
- the next candidate must show why the **predictive organization itself** belongs to the recurrently coupled component, not merely that some nonzero bridge exists.
