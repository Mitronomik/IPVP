# Pilot-0 — Amendment X1: Frankenstein conjunction control

**Status:** pre-run additive amendment to the frozen Pilot-0 protocol.  
**Purpose:** test whether mere co-occurrence of predictive relevance and reciprocal recurrence in one declared physical system is sufficient to distinguish an integrated predictor from a disjoint product.

This amendment does **not** modify v1.5, Sandbox-M0, Gate S, Gate R/F, or R2X1. It adds one adversarial product control before constructing a positive predictive-recurrent controller.

## X1 system

Construct the direct product of two controls already frozen and reproduced:

1. **Predictive passive history tape**
   \[
   H_t=(Y_{t-1},Y_{t-2}),
   \]
   driven by the S1 hidden-Markov environment. R2X1 established
   \[
   J_H=I(H_t;Y_{t+1}\mid Y_t)>0,
   \qquad E_H^{probe}=0.
   \]

2. **Independent autonomous 4-bit LFSR**
   \[
   L_t=(L_1,L_2,L_3,L_4),
   \]
   with
   \[
   (L_1',L_2',L_3',L_4')=(L_2,L_3,L_4,L_1\oplus L_4).
   \]
   It is independent of the S1 environment. R2X1 established external predictive relevance zero and a reciprocal internal cut with \(E^{probe}=1\) bit.

The combined internal state is

\[
Z_t=(H_t,L_t).
\]

The LFSR starts uniform on all 16 states and remains uniform because its dynamics is a permutation.

## Preregistered predictive expectations

Because \(L_t\) is independent of the environment and of \(H_t\), the product must satisfy

\[
I(Z_t;Y_{t+1}\mid Y_t)
=
I(H_t;Y_{t+1}\mid Y_t)>0.
\]

Exact structural checks:

\[
Y_{t+1}\perp L_t\mid H_t,Y_t,
\]

and

\[
I(L_t;Y_{t+1}\mid Y_t)=0.
\]

The numerical display value for \(J_Z\) is preregistered to equal the already frozen R2X1 history-shift value up to floating log tolerance; the exact independence checks are primary.

## Preregistered physical cuts

The recurrence probe uses a fixed external drive \(Y=0\) only to isolate internal causal coupling.

### Disconnect cut

\[
\pi_{disc}=\{H_1,H_2\}\mid\{L_1,L_2,L_3,L_4\}.
\]

Because the two subsystems are a direct product,

\[
C^{probe}_{H\to L}=0,
\qquad
C^{probe}_{L\to H}=0,
\]

hence

\[
\boxed{E^{probe}_{\pi_{disc}}=0.}
\]

### LFSR-loop cut of the full six-component system

\[
\pi_{loop}=\{L_1\}\mid\{H_1,H_2,L_2,L_3,L_4\}.
\]

Using the same one-microbit overwrite budget as previous recurrence controls, preregister:

\[
\boxed{E^{probe}_{\pi_{loop}}(1)=1\text{ bit}.}
\]

## Interpretation rule

If all expectations hold, X1 is marked **EXPOSED**, not PASS.

It establishes a counterexample to the naive rule

\[
\big[J>0\big]\land\big[\exists\pi:E^{probe}_\pi>0\big]
\Rightarrow
\text{integrated predictive recurrent process}.
\]

This does **not** by itself refute the stronger subject-integrity program of v1.5, because the full cut profile contains the disconnect witness \(E_{\pi_{disc}}=0\). It does show that a single recurrence score, a maximum over cuts, or mere coordinate-wise conjunction is insufficient.

No new scalar or post-hoc threshold may be introduced in response to X1.
