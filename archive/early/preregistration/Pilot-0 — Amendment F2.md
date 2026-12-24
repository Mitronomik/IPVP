# Pilot-0 — Amendment F2

## Status

**Pre-run additive amendment for independent local replication.** F2 does not modify v1.5, Sandbox-M0, or earlier preregistrations/results. It is an adversarial test of the physical-factorization Anchor exposed by I1.

## Purpose

Gate I1 produced a 3-bit recurrent controller whose original bit factorization has:

- the same controlled predictive organization as its passive twin;
- the same mortality, \(\mathcal D_K\), and viability;
- reciprocal internal probe influence across every preregistered bit cut.

F2 asks whether that apparent co-localization of prediction and recurrence is invariant to an **invertible state-coordinate change of the same finite dynamical system**.

This is not a consciousness test and adds no scalar.

---

# 1. Original I1 recurrent state equation

Over \(GF(2)\), with current accessible observation \(Y_t\), the I1 recurrent internal update is

\[
z_{t+1}=A_z z_t\oplus b_zY_t,
\]

with

\[
A_z=
\begin{pmatrix}
1&1&0\\
0&1&1\\
1&0&1
\end{pmatrix},
\qquad
b_z=
\begin{pmatrix}0\\0\\1\end{pmatrix}.
\]

The native policy reads only

\[
H_t=z^1_t\oplus z^2_t\oplus z^3_t
\]

and \(Y_t\).

I1 found the minimal predictive support in this bit basis to be

\[
\mathcal Q_{pred}^{(z)}=\{\{z^1,z^2,z^3\}\}.
\]

---

# 2. Frozen invertible coordinate transform

Define a new internal coordinate vector

\[
q_t=Tz_t
\]

with

\[
T=
\begin{pmatrix}
1&1&1\\
1&0&0\\
0&1&0
\end{pmatrix},
\qquad
T^{-1}=
\begin{pmatrix}
0&1&0\\
0&0&1\\
1&1&1
\end{pmatrix}.
\]

Thus

\[
\boxed{q^1_t=z^1_t\oplus z^2_t\oplus z^3_t=H_t.}
\]

The transform is bijective on the eight internal states.

The transformed dynamics are preregistered as

\[
q_{t+1}=A_q q_t\oplus b_qY_t,
\]

where

\[
A_q=TA_zT^{-1}
=
\begin{pmatrix}
0&0&0\\
0&1&1\\
1&1&0
\end{pmatrix},
\qquad
b_q=Tb_z
=
\begin{pmatrix}1\\0\\0\end{pmatrix}.
\]

Hence

\[
\boxed{q^1_{t+1}=Y_t.}
\]

The predictive coordinate is overwritten directly by the current observation and receives no causal input from \(q^2,q^3\).

---

# 3. Exact equivalence requirement

F2 preregisters that the transformed controller is the same closed-loop finite process under a state relabeling.

For every internal state, current observation and transition:

\[
T f_z(z,Y)=f_q(Tz,Y).
\]

The native policy is unchanged because it reads \(H=q^1\).

The full 72-state Sandbox kernels must satisfy exact permutation isomorphism:

\[
K_q((Tz,e)\to(Tz',e'))
=
K_z((z,e)\to(z',e')).
\]

Therefore whole-state predictive information, external behavior, mortality and viability are not new physical effects of the coordinate change.

This is standard state-space realization equivalence, not an IPVP novelty claim.

---

# 4. Predictive-support preregistration

For the frozen action-clamp horizons

\[
H\in\{1,2,4\},
\]

F2 predicts:

\[
\boxed{\mathcal Q_{pred}^{(z)}=\{\{0,1,2\}\}}
\]

in the original bit basis, but

\[
\boxed{\mathcal Q_{pred}^{(q)}=\{\{0\}\}}
\]

in the transformed basis.

The whole-state controlled predictive joint is related only by the bijection \(T\), so the whole-state diagnostic

\[
I(Z;F_H\mid B^{acc},U)
\]

must be numerically invariant.

The change is in the **component support decomposition**, not in the total predictive content.

---

# 5. Recurrence/factorization preregistration

In the original \(z\)-bit factorization, I1 preregisters reciprocal binary-probe witnesses across all three physical bit cuts and a strongly connected direct dependency graph on the full predictive support.

In the transformed \(q\)-factorization:

\[
q^1_{t+1}=Y_t,
\]

so neither \(q^2_t\) nor \(q^3_t\) can influence the next predictive coordinate \(q^1_{t+1}\).

For the separating cut

\[
\{q^1\}\mid\{q^2,q^3\},
\]

there is a forward witness from \(q^1\) into the mask subsystem, but no reverse witness into \(q^1\). Therefore the preregistered binary reciprocal probe is

\[
\boxed{E^{probe}=0}
\]

on this cut.

Since the transformed minimal predictive support is the singleton \(\{q^1\}\), it has no nontrivial internal recurrent cut.

---

# 6. Expected Gate F2 result

The preregistered confirmatory status is

\[
\boxed{\text{Gate F2 = EXPOSED}.}
\]

`EXPOSED` means:

1. the I1 closed-loop dynamics are exactly isomorphic under the frozen invertible coordinate transform;
2. whole-state predictive content is preserved;
3. the original component basis yields an apparently integrated recurrent predictive support;
4. the transformed component basis localizes prediction to one feed-forward memory coordinate while recurrent mask dynamics sit downstream;
5. therefore the I1 `integrated predictor` verdict is **not invariant to unanchored state factorization**.

This does **not** prove that recurrence is meaningless under a fixed physical factorization. It proves that an abstract software-state basis cannot itself serve as the physical anchor.

No epsilon threshold, new integration scalar, or preferred basis is introduced after this result.

---

# 7. Interpretation rule

If F2 is reproduced, I1 remains a valid implementation test showing that the code can distinguish two frozen bit-level mechanisms, but it is **downgraded as evidence for factorization-robust integrated predictive recurrence**.

The scientific problem is localized to the existing Anchor primitives:

\[
\boxed{\text{physical factorization} + \text{local intervention semantics}.}
\]

Before moving to random-RNN / trained-RNN comparisons, future neural benchmarks must preregister at least two physically motivated factorizations and must not infer subject integrity from a coordinate-dependent abstract state basis.
