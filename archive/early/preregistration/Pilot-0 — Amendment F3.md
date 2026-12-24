# Pilot-0 — Amendment F3

**Status:** additive pre-run amendment for independent replication.  
**Parent expected tag:** `pilot0-a1-v1`.  
**Gate:** F3 — physical-granularity factorization stress-test.

## 1. Purpose

F2 showed that an arbitrary invertible change of hidden-state coordinates can change the apparent predictive support and recurrence structure. A1 then showed that this coordinate attack is blocked **only conditionally** when physical components and physical intervention semantics are held fixed.

F3 asks the harder question left open by v1.5 and Sandbox-M0:

> Can two reasonable **physical granularities of the same fixed hardware**, under the **same underlying micro-intervention budget**, produce qualitatively opposite recurrence/subject-integrity conclusions?

No coordinate transformation is used in F3.

## 2. Frozen physical micro-components

The physical system consists of four Boolean latches:

\[
(x_0,x_1,x_2,x_3)\in\{0,1\}^4.
\]

These four latches are the intervention anchor. The allowed intervention family is inherited from Amendment RFH1:

- baseline;
- overwrite exactly one physical latch in the source component to `0`;
- overwrite exactly one physical latch in the source component to `1`.

No multi-latch macro intervention is introduced.

The evaluation ensemble is also inherited from RFH1: uniform over all 16 physical microstates.

Frozen horizons:

\[
T\in\{1,2,4\}.
\]

## 3. Two preregistered physical granularities

### Fine granularity

Four components:

\[
\mathcal G_{fine}=\{\{x_0\},\{x_1\},\{x_2\},\{x_3\}\}.
\]

All seven unique nontrivial bipartitions are retained.

### Paired granularity

Two fixed adjacent physical blocks:

\[
\mathcal G_{pair}=\{\{x_0,x_1\},\{x_2,x_3\}\}.
\]

This granularity has one component bipartition:

\[
\pi_{pair}=\{x_0,x_1\}\mid\{x_2,x_3\}.
\]

The paired granularity does **not** receive new block-wise interventions. It reuses only the same physical single-latch intervention family belonging to the source block.

## 4. Exact zero/nonzero recurrence diagnostic

For each physical cut and each direction, construct the finite interventional channel from the frozen single-latch codebook to the target trajectory over horizon \(T\).

A direction is called **exactly positive** iff at least two channel rows differ symbolically. It is **exactly zero** iff every allowed intervention produces the identical target-trajectory distribution.

A cut is reciprocal on horizon \(T\) iff both directions are exactly positive.

The full horizon/cut profile is primary. No threshold and no new scalar are introduced.

BA capacities may be reported as diagnostics, but the gate verdict is based on exact channel-row equality/inequality.

## 5. Robust positive control — four-bit ring

Dynamics:

\[
x_0'=x_3,\quad x_1'=x_0,\quad x_2'=x_1,\quad x_3'=x_2.
\]

### Preregistered prediction

Every nontrivial fine cut of a directed cycle has at least one physical edge in each direction. Under the frozen micro-intervention family, every fine cut must therefore have a reciprocal witness within the preregistered horizons.

The paired cut must also be reciprocal.

Expected qualitative verdict:

\[
Fine=1,\qquad Paired=1.
\]

The exact channel for the shared physical cut

\[
\{x_0,x_1\}\mid\{x_2,x_3\}
\]

must be identical whether read from the fine or paired analysis.

## 6. Adversarial system — reciprocal core with physical sink latches

Dynamics:

\[
\boxed{
x_0'=x_2,\qquad
x_1'=x_0,\qquad
x_2'=x_0,\qquad
x_3'=x_2.
}
\]

Here \(x_0\leftrightarrow x_2\) is a reciprocal core, while \(x_1\) and \(x_3\) are one-way physical sink/fanout latches: neither is read by any future update.

### Fine-grain prediction

At fine granularity, physical cuts that place one or both sink latches on the source side without the active core must have a zero direction for all preregistered horizons.

The exact preregistered nonreciprocal canonical cuts are:

\[
\begin{aligned}
&\{x_0,x_2\}\mid\{x_1,x_3\},\\
&\{x_0,x_1,x_2\}\mid\{x_3\},\\
&\{x_0,x_2,x_3\}\mid\{x_1\}.
\end{aligned}
\]

Therefore the fine all-cut reciprocity verdict must be:

\[
Fine=0.
\]

The zero result for the singleton sink direction is structural, not estimator-dependent: the update rule for \((x_0,x_1,x_2)\) never reads \(x_3\), and symmetrically no future non-\(x_3\) state can depend causally on an intervention applied only to \(x_3\).

### Paired-grain prediction

At paired granularity:

\[
A=\{x_0,x_1\},\qquad B=\{x_2,x_3\}.
\]

The reciprocal core crosses the only macro cut:

\[
x_0\rightarrow x_2',\qquad x_2\rightarrow x_0'.
\]

Single-latch interventions `do(x0=0/1)` and `do(x2=0/1)` provide exact one-bit directional witnesses at \(T=1\).

Therefore:

\[
Paired=1.
\]

## 7. Preregistered F3 outcome

Expected status:

\[
\boxed{Gate\ F3=EXPOSED.}
\]

Required pattern:

| System | Fine granularity | Paired granularity |
|---|---:|---:|
| 4-bit ring | 1 | 1 |
| reciprocal core + sink latches | 0 | 1 |

The physical channel for the shared paired cut must remain exactly unchanged. The qualitative flip therefore comes solely from changing which physical subcuts are represented as component cuts, not from changing dynamics, ensemble, or intervention power.

## 8. Interpretation rule

If the preregistered pattern is reproduced:

1. F3 **does not** claim that coarse-graining is invalid.
2. F3 **does not** identify a preferred physical scale.
3. F3 shows that a subject-integrity / recurrence verdict can change under a reasonable physical grouping even after the intervention semantics are anchored at the micro-latch level.
4. Therefore a single chosen granularity cannot be treated as a fundamental recurrence coordinate without an additional scale-selection principle.
5. No post-hoc threshold, minimum-cut scalar, or “optimal” granularity may be introduced in response to F3.
6. The correct object remains a multigranular profile/family until an independently justified physical scale-selection principle exists.

## 9. Prior-art status

Variation of causal descriptions and causal-information measures across spatial/temporal coarse grainings is established prior art (e.g. causal-emergence and multiscale causal-model literature). F3 makes no novelty claim for the general phenomenon.

Our use is narrower: F3 is an adversarial test of the current IPVP recurrence/subject branch under the exact Anchor requirements already stated in v1.5.
