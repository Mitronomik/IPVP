# Pilot-0 — Amendment A1

## Intervention-Anchor Gate after F2

**Status:** confirmatory preregistration amendment.  
**Parent checkpoint:** `pilot0-f2-v1` / commit `bbd0186`.  
**Purpose:** determine whether the F2 change-of-basis counterexample persists when the *same physical intervention family* is transported through the coordinate change, rather than replacing it with new coordinate-wise interventions.

This amendment does **not** modify v1.5 and does **not** claim to solve the Anchor Problem.

---

## 1. Object under test

Use the exact recurrent I1 controller and the exact invertible GF(2) transformation already frozen in Gate F2:

\[
q=Tz,
\qquad
T=
\begin{pmatrix}
1&1&1\\
1&0&0\\
0&1&0
\end{pmatrix}.
\]

Gate F2 showed that if the coordinates of either basis are simply declared to be physical components, the predictive-support and recurrence verdicts change.

A1 asks a narrower question:

> Does that ambiguity remain if the physical intervention semantics are held fixed?

---

## 2. Frozen physical intervention family

The microphysical realization for A1 is three addressable binary latches

\[
z=(z_0,z_1,z_2).
\]

The allowed local physical intervention family is

\[
\Xi_z^{phys}
=
\{do(z_i:=b): i\in\{0,1,2\},\ b\in\{0,1\}\}.
\]

Each intervention overwrites one physical latch and leaves the other two latch states unchanged before the native update.

No additional intervention is added after viewing results.

---

## 3. Transported representation of the same interventions

For every physical intervention \(\xi\in\Xi_z^{phys}\), its representation in q coordinates is defined by conjugacy:

\[
\boxed{
\tilde \xi(q)
=
T\,\xi(T^{-1}q).
}
\]

Explicitly:

\[
do(z_0=b):
\quad
q'=(q_0\oplus q_1\oplus b,\ b,\ q_2),
\]

\[
do(z_1=b):
\quad
q'=(q_0\oplus q_2\oplus b,\ q_1,\ b),
\]

\[
do(z_2=b):
\quad
q'=(q_1\oplus q_2\oplus b,\ q_1,\ q_2).
\]

These are the same physical interventions expressed in different coordinates.

---

## 4. Forbidden substitution

A1 separately constructs the coordinate-wise family

\[
\Xi_q^{coord}
=
\{do(q_i:=b):i\in\{0,1,2\},\ b\in\{0,1\}\}.
\]

This family is **not assumed** to be physically equivalent to \(\Xi_z^{phys}\).

In particular,

\[
do(q_0=0)
\]

with \(q_1,q_2\) held fixed corresponds in z coordinates to

\[
z_2:=z_0\oplus z_1,
\]

which is a state-dependent operation rather than a single-latch hard overwrite.

---

## 5. Preregistered exact tests

### A1.1 Intervention conjugacy

For every state, physical latch, and overwrite value:

\[
T\,do(z_i=b)(z)
=
\widetilde{do(z_i=b)}(Tz).
\]

Expected: **exact equality**.

### A1.2 Post-intervention closed-loop conjugacy

Intervene before the native I1 step. The complete 72-state closed-loop transition row after each physical intervention must be identical under the state relabeling \(T\).

Expected: **exact equality for all states and all six physical interventions**.

### A1.3 Intervention-family comparison

Both families contain six distinct state maps.

Preregistered prediction:

\[
\boxed{
T\Xi_z^{phys}T^{-1}
\neq
\Xi_q^{coord}
}
\]

and, for this frozen transformation,

\[
\boxed{
\left(T\Xi_z^{phys}T^{-1}\right)
\cap
\Xi_q^{coord}
=\varnothing.
}
\]

No approximate tolerance is used.

---

## 6. Gate status

A1 passes only if all exact equalities above hold.

The preregistered status string is:

`PASS_CONDITIONAL_ON_PHYSICAL_INTERVENTION_ANCHOR`

This means only:

1. F2 does not constitute a contradiction for a hardware realization whose microcomponents and local interventions are fixed independently of the state coordinate chart;
2. coordinate-wise \(q\) interventions are a different physical experimental family, not a harmless relabeling of the original experiment.

It **does not** mean:

- that the correct physical factorization has been derived;
- that \(\Xi_{diag}\) has been derived from first principles;
- that recurrence is coordinate invariant without an anchor;
- that biological/neural units are identifiable from currently available interventions;
- that Anchor Problem is solved.

The surviving statement is therefore conditional:

\[
\boxed{
\text{physical component claims require a fixed physical intervention semantics.}
}
\]

---

## 7. Prior-art status

No novelty claim is attached to intervention-based causal identifiability. Causal representation learning literature already studies recovery of latent causal variables under hard interventions and explicitly distinguishes observational equivalence from intervention-supported identifiability.

Our use here is only an adversarial application to the factorization anchor of IПВП.
