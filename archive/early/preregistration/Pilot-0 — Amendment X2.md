# Pilot-0 — Amendment X2: structural subject-integrity diagnostic

**Status:** pre-run additive amendment to the frozen Pilot-0 protocol.  
**Purpose:** after X1 exposed the failure of `predictive > 0 AND recurrence somewhere > 0`, test the weakest non-scalar structural repair that is already suggested by standard causal irreducibility / strong-connectivity prior art.

This amendment does **not** modify v1.5, Sandbox-M0, Gate S, Gate R/F, R2X1, or X1. It does not define a consciousness measure and does not claim novelty.

## 1. Prior-art status fixed before the run

The underlying idea that a candidate whole must be causally irreducible under physical partitions is not new. IIT evaluates candidate systems by causal cuts/minimum partitions, and IIT 4.0 notes that system integrated information is zero when a system is not strongly connected in graph-theoretic terms. Integrated Information Decomposition (ΦID) further shows that what is often called “integration” aggregates heterogeneous information-dynamic modes.

Therefore X2 deliberately does **not** introduce a new integration scalar, MIP, Φ-like quantity, or novelty claim.

Known result / imported idea:
- causal irreducibility under partitions;
- graph-theoretic strong connectivity as a necessary structural property;
- finite-channel fact: channel capacity is zero iff all input rows are identical.

Our application:
- apply only a zero/nonzero interventional cut-profile to the already separate Pilot-0 predictive and recurrence branches;
- demand that prediction and reciprocal causal connectedness occur on the **same predeclared physical component set**.

## 2. Fixed recurrence horizons

Use the already frozen finite recurrence horizons

\[
\mathcal T_R=\{1,2,4\}.
\]

This matters because a deterministic causal influence can be masked at \(T=1\) by the evaluation ensemble. A cut is therefore not declared disconnected merely because its one-step channel has zero capacity.

## 3. Exact zero/nonzero channel criterion

For a finite intervention channel \(U\to B_{1:T}\):

\[
C(U\to B_{1:T})=0
\iff
P(B_{1:T}|u)=P(B_{1:T}|u')\quad\forall u,u'.
\]

Thus zero/nonzero status is tested by exact rational equality of channel rows. No Blahut–Arimoto value, tolerance, or arbitrary threshold is used for X2.

## 4. Probe irreducibility of a fixed physical block

Let a predeclared internal block contain \(n\ge2\) physical microcomponents \(Q=\{q_1,\ldots,q_n\}\).

Enumerate every nontrivial bipartition once:

\[
\pi=A|Q\setminus A.
\]

For each cut and each \(T\in\{1,2,4\}\), construct the same one-microbit overwrite channels frozen in earlier recurrence gates.

A cut is **reciprocally probe-connected** iff there exists at least one preregistered horizon \(T\) at which both directional capacities are positive.

The block is **probe-irreducible** iff every nontrivial bipartition is reciprocally probe-connected.

This is a boolean Pilot-0 structural diagnostic, not a fundamental coordinate.

## 5. Predictive status of the same block

For the controlled predictive experiment already established by Gate S, a physical block \(Q_t\) is predictive iff

\[
Q_t\not\perp F_H\mid B_t^{acc},U
\]

by exact probability equalities.

The displayed conditional mutual information \(J\) is secondary; exact conditional independence is primary.

## 6. X2 same-block candidate

For Pilot-0 only, define

\[
\boxed{
\mathrm{Core}_{X2}(Q)
=
\mathrm{Predictive}(Q)
\land
\mathrm{ProbeIrreducible}(Q).
}
\]

This is not inserted into \(\Gamma\), is not called consciousness, and is not a solution to the Anchor Problem. It is an adversarial structural gate against the exact X1 Frankenstein product.

## 7. Four preregistered systems

### A. Passive predictive shift

\[
H_{1,t+1}=Y_t,\qquad H_{2,t+1}=H_{1,t}.
\]

Expected:

\[
Predictive=1,\quad ProbeIrreducible=0,\quad Core_{X2}=0.
\]

### B. Independent autonomous LFSR

Use the already frozen 4-bit LFSR, independent of the S1 environment.

Expected:

\[
Predictive=0.
\]

Across the full all-cut profile, preregister:

\[
ProbeIrreducible=1
\]

when the full horizon set \(\{1,2,4\}\) is used. At least one LFSR cut is expected to be masked at \(T=1\) but become reciprocal at a later preregistered horizon; this is an intended check against a one-step false negative.

Thus:

\[
Core_{X2}=0.
\]

### C. X1 Frankenstein product

\[
Q=(H_1,H_2,L_1,L_2,L_3,L_4).
\]

Expected:

\[
Predictive=1,
\]

but the tape|LFSR cut remains exactly zero in both directions at every preregistered horizon, hence

\[
ProbeIrreducible=0,\qquad Core_{X2}=0.
\]

### D. Integrated recurrent predictive twin

Define two physical internal components \(A,B\), initialized

\[
A_0=B_0=0,
\]

and driven by the same S1 observations:

\[
\boxed{
A_{t+1}=Y_t\oplus B_t,
\qquad
B_{t+1}=A_t.
}
\]

At evaluation time \(t=2\):

\[
(A_2,B_2)=(Y_1,Y_0).
\]

Therefore its exact predictive joint must equal the already frozen passive two-bit history state:

\[
P(A_2,B_2,Y_2,Y_3)
=
P(Y_1,Y_0,Y_2,Y_3).
\]

So preregister:

\[
J_{AB}=J_{shift}>0.
\]

For recurrence probing, fix external drive \(Y=0\). Then

\[
A'=B,\qquad B'=A,
\]

so the only bipartition \(A|B\) is reciprocally probe-connected already at \(T=1\).

Expected:

\[
Predictive=1,\quad ProbeIrreducible=1,\quad Core_{X2}=1.
\]

## 8. Preregistered outcome table

| system | predictive | probe-irreducible | same-block X2 |
|---|---:|---:|---:|
| passive shift | 1 | 0 | 0 |
| independent LFSR | 0 | 1 | 0 |
| Frankenstein product | 1 | 0 | 0 |
| integrated recurrent predictor | 1 | 1 | 1 |

Gate X2 is **PASS** only if the entire table is reproduced exactly and the integrated predictor's predictive joint equals the passive-shift joint exactly.

## 9. Interpretation limit

PASS does **not** establish a final subject-boundary criterion. A weak bidirectional nuisance coupling could potentially make otherwise distinct modules probe-connected, especially outside exact finite systems. X2 only tests whether the full zero/nonzero cut-profile is sufficient to defeat the exact disconnected-product counterexample X1 without inventing another scalar.

A later adversarial test must target weak/irrelevant bridges before any psychophysical interpretation.
