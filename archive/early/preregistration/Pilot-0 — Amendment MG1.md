# Pilot-0 — Amendment MG1

**Status:** additive pre-run amendment for independent replication.  
**Parent expected tag:** `pilot0-f3-v1`.  
**Gate:** MG1 — complete multigranular recurrence profile over the physical factorization lattice.

## 1. Motivation

F3 showed that the same fixed Boolean hardware and the same single-latch intervention budget can receive opposite all-cut reciprocity verdicts at fine versus paired physical granularities. MG1 does **not** respond by choosing a preferred scale.

Instead, MG1 freezes the entire set-partition lattice of the four physical latches and publishes the recurrence profile over every nontrivial physical factorization.

No new scalar, threshold, `ANY`, `ALL`, minimum, maximum, or scale-selection rule is introduced.

## 2. Frozen physical system and interventions

The physical micro-components remain exactly the four Boolean latches

\[
(x_0,x_1,x_2,x_3).
\]

The intervention family is unchanged from RFH1/A1/F3:

- baseline;
- overwrite exactly one physical source latch to `0`;
- overwrite exactly one physical source latch to `1`.

The evaluation ensemble remains uniform over all 16 physical microstates. Frozen horizons remain

\[
T\in\{1,2,4\}.
\]

## 3. Complete factorization family

For four labelled physical latches the complete set-partition family has Bell number

\[
B_4=15.
\]

Block-count distribution:

- one 4-block fine factorization;
- six 3-block factorizations;
- seven 2-block factorizations;
- one 1-block factorization.

The 1-block factorization has no internal component cut and is therefore published as

\[
\mathrm{NA}_{no\ internal\ cut},
\]

not as PASS.

The remaining 14 factorizations are evaluated.

For each factorization, **all** unique nontrivial bipartitions of its macro-components are mapped back to their underlying physical micro-latch cut and evaluated with the unchanged micro-intervention family.

## 4. Cut-deletion monotonicity lemma

Let \(\mathcal G_f\) be a finer physical factorization and \(\mathcal G_c\) a coarsening obtained only by grouping fine components.

Every cut expressible at \(\mathcal G_c\) is also an expressible physical cut at \(\mathcal G_f\):

\[
\mathcal C(\mathcal G_c)\subseteq \mathcal C(\mathcal G_f).
\]

If the physical dynamics, intervention family, evaluation ensemble, horizons, and shared-cut channel are unchanged, then the binary verdict

\[
R(\mathcal G)=1
\iff
\text{every }\pi\in\mathcal C(\mathcal G)
\text{ has a reciprocal witness on some preregistered horizon}
\]

obeys

\[
\boxed{R(\mathcal G_f)=1\Rightarrow R(\mathcal G_c)=1.}
\]

This is a mathematical consequence of set inclusion, not an empirical hypothesis.

The converse need not hold: FAIL may become PASS because coarse-graining deletes fault-line cuts.

Therefore searching the factorization lattice for a passing coarse scale is structurally biased for this binary all-cut gate.

## 5. Robust control — 4-bit directed ring

The F3 ring is retained:

\[
x_0'=x_3,\quad x_1'=x_0,\quad x_2'=x_1,\quad x_3'=x_2.
\]

Preregistered prediction:

\[
\boxed{14/14\text{ evaluable physical factorizations PASS}.}
\]

Block-count profile:

| Blocks | PASS | FAIL |
|---:|---:|---:|
| 4 | 1 | 0 |
| 3 | 6 | 0 |
| 2 | 7 | 0 |

No PASS→FAIL violation is allowed along any refinement-to-coarsening relation.

## 6. Adversarial control — hidden-sink hardware

Retain the F3 dynamics:

\[
x_0'=x_2,\qquad
x_1'=x_0,\qquad
x_2'=x_0,\qquad
x_3'=x_2.
\]

The preregistered PASS factorization family is exactly:

\[
\begin{aligned}
&\{\{0\},\{1,2,3\}\},\\
&\{\{0,1\},\{2,3\}\},\\
&\{\{0,1,3\},\{2\}\},\\
&\{\{0,3\},\{1,2\}\}.
\end{aligned}
\]

All ten other evaluable factorizations must FAIL.

Block-count prediction:

| Blocks | PASS | FAIL |
|---:|---:|---:|
| 4 | 0 | 1 |
| 3 | 0 | 6 |
| 2 | 4 | 3 |

Across the factorization refinement Hasse-cover relations, exactly **10** preregistered FAIL→PASS flips occur and **0** PASS→FAIL flips occur.

## 7. Preregistered MG1 outcome

Expected status:

\[
\boxed{Gate\ MG1=EXPOSED.}
\]

`EXPOSED` means:

1. the robust ring is stable across the complete evaluable factorization family;
2. the hidden-sink system has a mixed 4-PASS/10-FAIL multigranular profile;
3. the cut-deletion monotonicity relation is reproduced exactly;
4. no single physical granularity is selected.

## 8. Interpretation

If MG1 reproduces the preregistered profile:

- a one-granularity recurrence verdict remains unsuitable as a fundamental subject coordinate;
- choosing a coarse scale because it yields PASS is explicitly forbidden;
- the primary object is the **full multigranular recurrence profile over a predeclared physical factorization family**;
- the 1-block top element is `NA`, not vacuous PASS;
- the profile is not collapsed to `ANY`, `ALL`, min, max, mean, or a new scalar;
- the physical-factorization Anchor Problem remains open.

## 9. Prior-art status

Multiscale causal descriptions and causal-strength changes under coarse-graining are established prior art, including causal-emergence and intervention-scale literature. MG1 makes no novelty claim for multiscale causation.

The Cut-Deletion Monotonicity Lemma is a direct theorem about the specific all-cut binary diagnostic used in Pilot-0: coarsening removes tested component cuts, so PASS is upward-monotone whenever shared physical channels and intervention semantics are held fixed.
