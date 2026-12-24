# Pilot-0 — Amendment X4

## Status

**Pre-run additive amendment.** This document does not modify v1.5, Sandbox-M0, or any earlier preregistration/result. It adds one adversarial diagnostic after X3.

## Motivation

X3 established an exact counterexample to the binary subject-integrity rule

\[
\text{predictive}>0
\land
\text{reciprocal capacity}>0\text{ across every cut}.
\]

A disconnected predictive tape × recurrent LFSR can be given an arbitrarily weak bidirectional bridge. For every \(\varepsilon>0\) in the X3 family, all physical cuts then have nonzero reciprocal causal witnesses even though the predictive content remains entirely in the history tape.

**X4 does not introduce an epsilon threshold.** Instead it asks a narrower question:

> Which already-declared physical internal components are actually needed to preserve the controlled predictive distribution, and is the causal dependency structure *within that same predictive support* bidirectionally connected?

This is a **cross-branch co-localization diagnostic only**. It must not be used to derive the physical factorization, the subject boundary, or \(P(\pi\mid\mathcal D)\).

---

## Prior-art status

The predictive-support construction below is not novel.

For a target \(F\), a minimal subset of candidate predictors that renders the remaining predictors conditionally irrelevant is a Markov-boundary / minimal predictive-sufficiency object. Closely related ideas are standard in Markov blanket feature selection, minimal sufficient statistics, predictive state representations, and computational mechanics.

The internal strong-connectivity check is also standard graph/causal-structure machinery and is conceptually weaker than IIT-style partition irreducibility.

Therefore X4 claims **no new theorem, no new scalar, and no new subject measure**.

---

# 1. Frozen predictive experiment

X4 reuses the exact controlled-prediction joints already frozen in R2X1/X1/X2/X3.

Let

\[
Z=(Z_1,\ldots,Z_n)
\]

be the already-factorized internal physical components, \(C\) the current accessible interface variable in the toy experiment, and \(F\) the controlled future target. In the general controlled formulation, the action-probe variable \(U\) is also part of the conditioning set; in the exact S1 toy used here it is fixed/trivial and therefore absent from the stored joint.

No new evaluation distribution is introduced.

---

# 2. Predictive sufficiency of a physical subset

For a pre-existing component subset

\[
Q\subseteq\{1,\ldots,n\},
\]

write \(Z_Q\) for those physical components and \(Z_{\bar Q}\) for their complement.

Define exact predictive sufficiency by

\[
\boxed{
F\perp Z_{\bar Q}\mid Z_Q,C
}
\]

(or \(F\perp Z_{\bar Q}\mid Z_Q,B^{acc},U\) in the general controlled notation).

All conditional-independence tests in X4 are rational cross-product identities. There is no MI tolerance.

---

# 3. Full minimal predictive-support family

Let

\[
\mathcal Q_{suff}
=
\{Q:F\perp Z_{\bar Q}\mid Z_Q,C\}.
\]

The inclusion-minimal sufficient subsets are

\[
\mathcal Q_{min}
=
\{Q\in\mathcal Q_{suff}:\nexists Q'\subsetneq Q,\;Q'\in\mathcal Q_{suff}\}.
\]

A minimal subset is called a **nontrivial predictive support** in this gate only if additionally

\[
F\not\perp Z_Q\mid C.
\]

The primary object is the full family

\[
\boxed{\mathcal Q_{pred}}.
\]

If several minimal predictive supports exist, **all are retained**. X4 is forbidden to select one post hoc.

A prediction-free negative control may have the empty set as a minimal sufficient subset; the empty set is not counted as a nontrivial predictive support.

---

# 4. Internal causal-dependency profile of the same support

For each \(Q\in\mathcal Q_{pred}\), construct a directed one-step physical dependency graph restricted to the same already-declared components.

For distinct components \(i,j\in Q\), place an edge

\[
i\to j
\]

iff there exists an assignment of all other physical internal components such that changing only component \(i\) changes the **exact distribution** of \(Z'_{j}\).

For stochastic kernels this compares exact rational next-bit marginals.

X4 records:

- the complete directed edge set inside each \(Q\);
- whether that graph is strongly connected.

This graph is a **structural diagnostic only**. It is not \(E^{probe}\), not \(E^{cap}\), and does not replace the recurrence branch of v1.5.

---

# 5. Confirmatory systems

X4 freezes four systems already used by earlier gates.

## A. Passive history shift

Predictive joint: the R2X1 history-shift joint.

Fixed-drive internal update:

\[
H_1'=0,\qquad H_2'=H_1.
\]

### Expected

\[
\mathcal Q_{pred}=\{\{H_1,H_2\}\}.
\]

Internal support edges:

\[
H_1\to H_2
\]

only. The support graph is not strongly connected.

---

## B. Independent LFSR

Predictive target is the independent S1 future already used in R2X1/X1/X2.

### Expected

The whole LFSR is predictively irrelevant:

\[
F\perp Z_{LFSR}\mid C.
\]

Hence the empty set is sufficient and

\[
\boxed{\mathcal Q_{pred}=\varnothing}.
\]

Its autonomous recurrence is not disputed; X4 simply localizes no external predictive content in it.

---

## C. X3 weak-bridge Frankenstein

Current predictive joint is **exactly** the X1 tape × independent-LFSR joint.

Prospective internal kernel uses the X3 confirmatory bridge

\[
\varepsilon=1/64.
\]

### Expected predictive support

All LFSR bits are conditionally redundant given the two history bits:

\[
F\perp L_{1:4}\mid H_1,H_2,C.
\]

Neither history bit alone is sufficient. Therefore

\[
\boxed{
\mathcal Q_{pred}
=\{\{H_1,H_2\}\}.
}
\]

### Expected internal support graph

Within that same support:

\[
H_1\to H_2
\]

but

\[
H_2\not\to H_1.
\]

The weak LFSR bridge therefore does **not** make the minimal predictive support strongly connected.

This expectation is frozen not only at \(1/64\) but for

\[
\varepsilon\in
\left\{
0,\frac1{256},\frac1{64},\frac1{16},\frac14
\right\}.
\]

No threshold is fitted.

---

## D. Integrated recurrent predictor

Predictive joint is the exact X2 twin of the passive history shift:

\[
(A_2,B_2)=(Y_1,Y_0).
\]

Fixed-drive recurrence:

\[
A'=B,\qquad B'=A.
\]

### Expected

\[
\mathcal Q_{pred}=\{\{A,B\}\}.
\]

Both direct dependencies exist:

\[
A\to B,
\qquad
B\to A.
\]

Thus the unique minimal predictive support is strongly connected.

---

# 6. Preregistered pattern

| System | Nontrivial minimal predictive support | Strongly connected *inside same support* |
|---|---|---:|
| passive shift | `{0,1}` | 0 |
| independent LFSR | none | 0 |
| weak-bridge Frankenstein | `{0,1}` | 0 |
| integrated recurrent predictor | `{0,1}` | 1 |

X4 is `PASS` iff the exact implementation reproduces this pattern and the weak-bridge support graph remains one-way for the frozen epsilon family.

---

# 7. What PASS means

A PASS would show only that:

1. X3's arbitrarily weak irrelevant bridge does not force irrelevant recurrent components into the minimal predictive support;
2. the passive predictor and weak-bridge Frankenstein localize predictive content to a one-way two-bit support;
3. the integrated predictor localizes the same predictive content to a two-bit support with reciprocal direct causal dependence.

This is stronger than the binary X2 connectivity gate for this counterexample, but it is **not** a final subject criterion.

---

# 8. Mandatory next attacks if X4 passes

X4 has known vulnerabilities that must be attacked before any theory update:

1. **Redundant / duplicated predictor:** deterministic copies can create multiple Markov boundaries. The full family must be preserved; no convenient boundary may be selected.
2. **Synergistic/XOR predictor:** individual components may be marginally nonpredictive while the joint is necessary. Exact sufficiency must survive this control.
3. **Distribution dependence:** Markov-boundary structure depends on the frozen evaluation experiment/distribution.
4. **Factorization dependence:** component supports inherit the physical factorization anchor.
5. **Recurrence mismatch:** strong connectivity is only a structural diagnostic and must not replace the pre-existing \(E^{probe}/E^{cap}\) branch.

No v1.6 text is licensed by X4 alone.
