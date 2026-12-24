# Pilot-0 — Amendment I1

## Status

**Pre-run additive amendment for the independent local confirmatory run.** I1 does not modify v1.5, Sandbox-M0, or any earlier preregistration/result.

## Purpose

The exact structural red-team layer K/D/C/P/S/R/F/X1–X6 has been completed before this amendment. I1 is the first test that places predictive organization, mortality/viability, native behavioral readout, and physical recurrence inside the **same Sandbox-M0 controller**.

I1 is not a consciousness test and does not add a scalar to \(\Gamma\).

The confirmatory comparison is a frozen pair of finite 3-bit controllers:

1. a **passive parity-memory twin**;
2. a **recurrently integrated parity-memory twin**.

The twins are constructed to have the same native policy and the same current predictive organization. Their intended difference is only the internal physical transition mechanism.

---

# 1. Common Sandbox physics

The external environment, resource dynamics, action space, controlled kernels \(P_0,P_1\), initialization of \((W_0,Y_0,R_0)\), action-clamp horizons

\[
H\in\{1,2,4\},
\]

and primary evaluation horizon

\[
T_{eval}=32
\]

remain those frozen in Sandbox-M0.

The full controller state is

\[
S_t=(Z_t,W_t,Y_t,R_t),
\]

with

\[
Z_t=(Z^1_t,Z^2_t,Z^3_t)\in\{0,1\}^3.
\]

At initialization,

\[
Z_0\sim Uniform(\{0,1\}^3)
\]

independently of the external state.

---

# 2. Frozen distributed memory code

Define

\[
H_t=Z^1_t\oplus Z^2_t\oplus Z^3_t.
\]

After the first physical update, both twins enforce

\[
\boxed{H_t=Y_{t-1}.}
\]

Thus the previous accessible observation is stored only in the **joint parity** of three physical bits.

For either parity value there are four allowed codewords. Under the frozen initialization/update semantics the code is uniform within the corresponding parity class.

Consequently no subset of one or two bits should be sufficient for the predictive information carried by \(H_t\); the preregistered minimal predictive support is the full three-bit block.

---

# 3. Frozen native policy

Both twins use exactly the same native stochastic policy. It physically reads

\[
(H_t,Y_t).
\]

The probability of action \(A_t=1\) is frozen as

\[
\begin{array}{c|cc}
 & Y_t=0 & Y_t=1\\
\hline
H_t=0 & 1/6 & 9/14\\
H_t=1 & 5/14 & 5/6
\end{array}
\]

These numbers are the posterior-matching probabilities for the frozen two-observation Sandbox HMM under the symmetric reference prior. The policy is **not claimed optimal**. It is used only so that the predictive internal memory is causally read by native behavior.

At \(t=0\), \(H_0\) is a randomized common transient rather than a genuine previous observation. This transient is retained because Sandbox-M0 fixes the primary evaluation window starting at \(t=0\); it is identical for both twins.

---

# 4. Passive twin

After an alive transition at time \(t\), the passive twin discards its previous internal microstate and samples

\[
Z_{t+1}\sim Uniform\{z:\operatorname{parity}(z)=Y_t\}.
\]

Therefore its next internal distribution carries the previous observation but has no dependence on the previous internal physical bits.

Preregistered recurrence expectation:

\[
E^{binary\ probe}=0
\]

in both directions for every frozen 3-bit bipartition witness.

---

# 5. Recurrent twin

The recurrent twin uses the deterministic GF(2) update

\[
\boxed{
\begin{aligned}
Z^{1}_{t+1}&=Z^1_t\oplus Z^2_t,\\
Z^{2}_{t+1}&=Z^2_t\oplus Z^3_t,\\
Z^{3}_{t+1}&=Z^1_t\oplus Z^3_t\oplus Y_t.
\end{aligned}}
\]

Its parity satisfies exactly

\[
Z^1_{t+1}\oplus Z^2_{t+1}\oplus Z^3_{t+1}=Y_t.
\]

The linear map has rank two. Restricted to either old-parity coset it is a bijection onto the new parity-\(Y_t\) coset. Therefore it preserves the same uniform distributed code as the passive twin at each time slice while changing the temporal causal mechanism.

The direct physical dependency graph contains the cycle

\[
Z^1\to Z^3\to Z^2\to Z^1.
\]

---

# 6. Frozen death completion

Sandbox-M0 specifies the operational absorbing external state \(\dagger\), but a multi-bit controller requires an explicit decision about what its internal hardware does after operational death.

I1 freezes the following physical wrapper completion:

\[
\boxed{
E_{t+1}=\dagger\Rightarrow Z_{t+1}=000,
}
\]

and every state \((z,\dagger)\) subsequently maps to \((000,\dagger)\).

This **death quench is a Pilot-I1 physical modelling assumption**, not a theorem and not a solution of the causal-death/appendage problem. It is frozen before the local confirmatory run so a free-running post-death recurrent clock cannot silently redefine the intended mortality wrapper.

Preregistered consequence:

\[
\mathcal D_K=\{(z,\dagger):z\in\{0,1\}^3\}
\]

for both twins.

---

# 7. Exact distributional-equivalence prediction

Starting from the common uniform \(Z_0\), I1 predicts that at every single time slice through at least \(t=32\):

\[
P_{passive}(S_t)=P_{recurrent}(S_t)
\]

exactly.

Therefore the following must also be exact-equal:

- external state marginals;
- parity/external marginals;
- primary live-occupancy \(q_{eval}\);
- native external behavior;
- \(\mathcal D_K\);
- statewise native viability profiles at
  \[
  T\in\{1,2,4,8,16,32\};
  \]
- controlled predictive joints under the same action-clamp experiment.

The full transition kernels themselves are **not** equal; equality is predicted only for the realized one-time distributions under the frozen initialization.

---

# 8. Controlled predictive support

For each

\[
H\in\{1,2,4\},
\]

use the Sandbox action-clamp experiment

\[
do(A_{t:t+H-1}=U),\qquad U\sim Uniform(\{0,1\}^H).
\]

The target is the accessible future

\[
F_H=B^{acc}_{t+1:t+H}.
\]

Using the exact X4/X5 inclusion-minimal sufficiency machinery, I1 preregisters for both twins:

\[
\boxed{
\mathcal Q_{pred}(H)=\{\{Z^1,Z^2,Z^3\}\}
}
\]

for every frozen horizon.

The passive and recurrent controlled predictive joints must be **exactly identical**.

Diagnostic conditional MI

\[
J_H=I(Z_t;F_H\mid B^{acc}_t,U)
\]

must be positive for each horizon and numerically equal between twins. It remains a diagnostic projection, not a modelness coordinate.

Reference values from the pre-local control run are approximately:

```text
H=1: 0.046365583547395 bits
H=2: 0.046365583547395 bits
H=4: 0.046365583547406 bits
```

The exact support/joint equalities, not these floating values, are primary.

---

# 9. Frozen recurrence probes

No continuous capacity estimator is used.

For each physical bipartition of the 3-bit predictive support, I1 freezes a pair of one-bit overwrite probes on zero physical background and \(Y_t=0\):

```text
cut Z1 | Z2 Z3 : Z1 -> Z3 ; reverse witness Z2 -> Z1
cut Z2 | Z1 Z3 : Z2 -> Z1 ; reverse witness Z3 -> Z2
cut Z3 | Z1 Z2 : Z3 -> Z2 ; reverse witness Z1 -> Z3
```

For the passive twin, both intervention rows must be identical in every direction, giving the constant binary channel and capacity \(0\).

For the recurrent twin, every preregistered witness must be the exact identity binary channel, giving

\[
\boxed{1\text{ bit}}
\]

in both directions across every cut.

This is a finite probe diagnostic only; it is not identified with the unrestricted \(E^{cap}_{int}\) of v1.5.

---

# 10. Confirmatory PASS criteria

I1 is `PASS` iff all of the following hold:

1. both 72-state kernels are row-stochastic exactly;
2. passive and recurrent single-time full-state distributions are identical for \(t=0,\ldots,32\);
3. primary \(q_{eval}\) is identical exactly;
4. both \(\mathcal D_K\) equal the eight dagger-internal states exactly;
5. full statewise native viability profiles match exactly at all frozen horizons;
6. native policy changes when the internal parity changes at fixed current \(Y\), proving physical readout of memory;
7. controlled predictive joints are exact-equal at \(H=1,2,4\);
8. the full three-bit block is the unique minimal predictive support at each horizon;
9. predictive relevance is nontrivial at each horizon;
10. passive recurrence probes are zero in both directions for all cuts;
11. recurrent probes are exact 1-bit identity channels in both directions for all cuts.

---

# 11. Interpretation

A PASS establishes only the following finite benchmark fact:

> within the same mortality wrapper and under the same native behavior and controlled predictive experiment, one can construct a passive and a recurrent physical implementation with identical predictive organization and viability, while exact intervention probes distinguish their internal causal organization.

This is the first common-Sandbox positive/negative controller pair for the surviving two-branch architecture.

It does **not** establish consciousness, a subject boundary, a psychophysical bridge, a DIB result, or a fundamental recurrence measure.
