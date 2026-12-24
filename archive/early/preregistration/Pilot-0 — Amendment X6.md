# Pilot-0 — Amendment X6

## Status

**Pre-run additive amendment.** X6 does not modify v1.5, Sandbox-M0, or any earlier preregistration/result.

## Purpose

X4/X5 define the primary predictive-localization object as the full family of inclusion-minimal physical supports that preserve the controlled future distribution. X6 tests a distinct failure mode:

> can that support machinery retain a prediction that exists only jointly across components, even when every component has zero marginal predictive information?

This is the standard XOR/pure-synergy adversarial case.

## Prior-art status

XOR synergy is established prior art in multivariate information theory and Partial Information Decomposition (PID). X6 claims no new definition of synergy and computes no PID atom as a theory coordinate.

X6 uses XOR only as an exact unit control for the existing predictive-support machinery.

---

# 1. Frozen exact predictive joint

Physical component ordering:

\[
Z=(X_1,X_2,N),
\]

where

\[
X_1,X_2,N\overset{ind}{\sim}\mathrm{Bernoulli}(1/2).
\]

The current conditioning variable is fixed/trivial:

\[
C=0.
\]

The future target is

\[
\boxed{F=X_1\oplus X_2.}
\]

The bit \(N\) is a physically present but predictively irrelevant appendage.

All eight internal microstates have probability \(1/8\). No sampling or numerical approximation is used.

---

# 2. Preregistered information pattern

X6 predicts exactly:

\[
F\perp X_1\mid C,
\]

\[
F\perp X_2\mid C,
\]

\[
F\perp N\mid C,
\]

but

\[
F\not\perp (X_1,X_2)\mid C.
\]

Diagnostic MI values are therefore

\[
I(X_1;F\mid C)=0,
\]

\[
I(X_2;F\mid C)=0,
\]

and

\[
\boxed{I(X_1,X_2;F\mid C)=1\text{ bit}.}
\]

These MI values are diagnostics only. No synergy scalar is added to \(\Gamma\).

---

# 3. Preregistered minimal predictive support

Using the X4/X5 exact sufficiency rule

\[
F\perp Z_{\bar Q}\mid Z_Q,C,
\]

X6 predicts that neither singleton is sufficient, while the pair \((X_1,X_2)\) is sufficient and nontrivial. The noise bit is unnecessary.

Therefore:

\[
\boxed{\mathcal Q_{pred}=\{\{X_1,X_2\}\}.}
\]

In zero-based code indexing:

```text
((0, 1),)
```

A selector that first discards all components with zero individual relevance would return the empty set and therefore fails this control.

---

# 4. Frozen physical-dynamics twins

The current predictive joint is identical for both twins. Only the prospective internal physical dynamics differ.

## A. Passive synergistic support

\[
X_1'=0,\qquad X_2'=X_1,\qquad N'=N.
\]

Expected internal dependency edges within the predictive support:

\[
X_1\to X_2
\]

only.

Thus the support is not strongly connected.

## B. Recurrent synergistic support

\[
X_1'=X_2,\qquad X_2'=X_1,\qquad N'=N.
\]

Expected support edges:

\[
X_1\to X_2,
\qquad
X_2\to X_1.
\]

Thus the same synergistic predictive support is strongly connected.

Strong connectivity remains only an X4 structural diagnostic; it is not promoted to \(E^{probe}\), \(E^{cap}\), a subject measure, or a consciousness coordinate.

---

# 5. Confirmatory PASS criteria

X6 is `PASS` iff all of the following are exact:

1. \(X_1\), \(X_2\), and \(N\) are individually conditionally independent of \(F\) given \(C\);
2. \((X_1,X_2)\) is not conditionally independent of \(F\);
3. diagnostic MI values are \(0,0,1\) bits as preregistered;
4. the full minimal predictive-support family is exactly `((0,1),)`;
5. the naive individually-relevant-bit set is empty;
6. the passive twin has only edge \(0\to1\) inside the support;
7. the recurrent twin has edges \(0\to1\) and \(1\to0\).

---

# 6. Interpretation

A PASS means only that the X4/X5 support enumerator is compatible with a purely joint/XOR predictive dependency and does not impose hidden marginal-relevance assumptions.

It does **not** establish a new synergy theory, a PID measure, a subject boundary, or a psychophysical claim.

After X6, the full support family remains the primary object.
