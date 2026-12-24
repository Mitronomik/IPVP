# Pilot-1 B3 — Temporal Recurrence Profile

**Status:** secondary preregistered replication analysis built after exploratory development inspection of B1-style recurrence responses. It is **not** a blind discovery test and does not amend ИПВП v1.5.

## Question

B1/B2 separate trained GRU from a random recurrent reservoir on predictive organization. B3 asks, independently of any readout or Bayesian decoder, whether the **physical perturbation propagation profile** of their recurrent state also differs.

This is the recurrence branch only. No predictive score enters its computation.

## Frozen contract

Reuse B1 without modification:

- model seeds: `11, 23, 37, 41, 53`;
- hidden size: 8;
- physical unit factorization: individual hidden units and fixed adjacent pairs;
- physical probe family: one implementation unit perturbed by `±0.25`;
- 128 natural held-out backgrounds;
- same B1 train/test data and deterministic training.

New recurrence horizons:

\[
T\in\{1,2,4\}.
\]

Baseline and perturbed states receive **the identical held-out future observation sequence**.

## Primary object

For each model seed, granularity, physical cut \(A|B\), direction, and horizon \(T\), retain the absolute perturbation-response profile.

For source unit \(i\) and destination unit \(j\):

\[
M_T(i,j)
=
\mathbb E_{background,\,sign}
\left[
|h^{pert}_{t+T,j}-h^{base}_{t+T,j}|
\right].
\]

Cut-direction response is the mean of the appropriate source→destination entries. Reciprocal cut response is the minimum of the two directions.

No threshold converts these values into a theory coordinate.

## Diagnostic projections

For display/status only, publish the mean reciprocal response across all cuts at each \(T\). Absolute values are primary.

Also publish

\[
\rho_4
=
\frac{\bar R(T=4)}{\bar R(T=1)}
\]

only together with \(\bar R(1),\bar R(2),\bar R(4)\). This normalized retention is not a fundamental measure.

## Predeclared replication pattern

B3 is called `PASS_TEMPORAL_RECURRENCE_PROFILE_SEPARATION` only if, for **both** fine and paired granularities:

1. every random-reservoir seed has larger mean reciprocal response at \(T=1\) than every trained-GRU seed;
2. every trained-GRU seed has larger \(T4/T1\) retention than every random-reservoir seed.

No fitted margin or post-hoc epsilon is allowed.

## Interpretation constraint

A PASS does **not** mean “more recurrence is better”. The anticipated pattern is the opposite:

- random recurrence may be stronger immediately;
- trained recurrence may be more persistent relative to its own initial response.

B3 therefore tests whether random and trained recurrent systems differ in their physical temporal response profile, not which has “more consciousness”.

The full cut-by-horizon profiles remain the scientific output.
