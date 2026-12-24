# Pilot-0 — Amendment X5

## Status

**Pre-run additive amendment.** This document does not modify v1.5, Sandbox-M0, or Gates K/D/C/P/S/R/F/R2X1/X1/X2/X3/X4. It adds one exact adversarial control for non-unique predictive supports after X4.

## Motivation

X4 localizes controlled predictive content by retaining the **full inclusion-minimal predictive-support family** rather than choosing one support. X5 tests the mandatory failure mode already known from Markov-boundary theory:

> deterministic or information-equivalent redundant variables can produce several distinct minimal Markov boundaries / predictive supports.

Therefore any downstream rule that silently chooses the support with the most convenient recurrence profile would be post-hoc selection.

X5 introduces **no new scalar** and does not attempt to solve subject boundaries.

## Prior-art status

Multiplicity of Markov boundaries under violations of the intersection property, including deterministic/information-equivalent variables, is established prior art. X5 is an adversarial application of that fact to the X4 predictive-support construction.

The primary prior-art reference for this control is:

- Statnikov, Lytkin, Lemeire & Aliferis (2013), *Algorithms for Discovery of Multiple Markov Boundaries*.

X5 makes no novelty claim about multiple Markov boundaries, information equivalence, conditional independence, or feature selection.

# 1. Frozen predictive experiment

X5 reuses the exact R2X1 history-shift predictive joint. At the evaluation slice the original two-bit predictor is

\[
(H_1,H_2)=(Y_1,Y_0),
\]

with current accessible interface \(C=Y_2\) and future target \(F=Y_3\).

No new environment, sampling distribution, MI threshold, or horizon is introduced.

# 2. Exact redundant-copy construction

Introduce four already-factorized physical bits in the fixed order

\[
(R_1,R_2,P_1,P_2).
\]

At the frozen evaluation slice impose the exact deterministic redundancy

\[
\boxed{
R_1=P_1=Y_1,
\qquad
R_2=P_2=Y_0.
}
\]

Thus the two physical copies carry context-independent equivalent predictive information at that slice.

# 3. Preregistered predictive-support family

X5 uses the X4 definition unchanged:

\[
F\perp Z_{\bar Q}\mid Z_Q,C
\]

with inclusion minimality and nontrivial predictive relevance.

Because each of the two predictive coordinates has two exact physical representatives, the preregistered full family is

\[
\boxed{
\mathcal Q_{pred}
=
\{
\{R_1,R_2\},
\{R_1,P_2\},
\{R_2,P_1\},
\{P_1,P_2\}
\}.
}
\]

In zero-based code indices:

\[
\boxed{
((0,1),(0,3),(1,2),(2,3)).
}
\]

No member of this family may be selected after inspecting recurrence.

# 4. Frozen recurrence variants

All recurrence checks reuse the exact one-step physical dependency graph from X4, restricted to the same support.

## A. Two passive redundant copies

\[
R_1'=0,\quad R_2'=R_1,
\]

\[
P_1'=0,\quad P_2'=P_1.
\]

Expected: no minimal predictive support is strongly connected.

## B. One recurrent + one passive redundant copy

\[
R_1'=R_2,\quad R_2'=R_1,
\]

\[
P_1'=0,\quad P_2'=P_1.
\]

Expected recurrence map:

\[
\boxed{
\{R_1,R_2\}:1,
\quad
\{R_1,P_2\}:0,
\quad
\{R_2,P_1\}:0,
\quad
\{P_1,P_2\}:0.
}
\]

This is the direct support-selection attack: choosing one information-equivalent boundary gives `recurrent`, while choosing another gives `non-recurrent`.

## C. Two recurrent redundant copies

\[
R_1'=R_2,\quad R_2'=R_1,
\]

\[
P_1'=P_2,\quad P_2'=P_1.
\]

Expected recurrence map:

\[
\boxed{
\{R_1,R_2\}:1,
\quad
\{R_1,P_2\}:0,
\quad
\{R_2,P_1\}:0,
\quad
\{P_1,P_2\}:1.
}
\]

Both preregistered physical copy-modules are internally recurrent, but the deterministic redundancy also creates mixed minimal predictive supports which are not recurrent.

# 5. Preregistered exposure criteria

Gate X5 returns `EXPOSED` iff all of the following exact statements hold:

1. the full predictive-support family is exactly
   \(((0,1),(0,3),(1,2),(2,3))\);
2. in the hybrid system, recurrence verdict depends on which information-equivalent minimal support is selected;
3. in the double-recurrent system, both physical copy-modules are recurrent but the mixed minimal supports are not;
4. therefore `ALL minimal supports recurrent` rejects even this double-recurrent redundant-copy construction;
5. `ANY minimal support recurrent` is true for both the hybrid and double-recurrent constructions and therefore does not resolve the multiplicity.

`EXPOSED` is the successful red-team outcome. It is not an implementation failure.

# 6. Interpretation frozen before run

If X5 is exposed, the allowed conclusion is:

\[
\boxed{
\text{X4 predictive-support localization survives, but no post-hoc support selection and no ANY/ALL aggregation is justified.}
}
\]

The primary object remains the complete family

\[
\mathcal Q_{pred}
\]

with the recurrence profile attached to every member.

X5 does **not** imply that a recurrent predictive copy is physically irrelevant, nor that a passive redundant copy destroys a legitimate recurrent core. It shows only that information-equivalent support multiplicity cannot itself decide which physical realization is the subject-relevant one.

Resolving that ambiguity requires additional physically grounded equivalence/factorization structure and therefore returns directly to the Anchor Problem. No new scalar, epsilon threshold, cardinality tie-break, or recurrence-based support selection may be added post hoc.

# 7. Next mandatory adversarial control

If X5 is reproduced, the next exact attack is **synergistic/XOR predictive support**: construct a target for which no single component is predictive but a joint physical support is, then test whether the X4/X5 conditional-independence machinery and recurrence co-localization behave correctly without smuggling in marginal relevance assumptions.
