# Pilot-0 — Gate S Formal Analysis

**Status:** post-K/D/C/P analytic result + exact toy benchmark.  
**Date:** 2026-08-27.  
**Relation to project:** does not modify `ИПВП — рабочая гипотеза проекта v1.5` and does not amend the frozen `Sandbox-M0` preregistration. It resolves Gate S procedurally by formally rejecting the current v1.5 modelness carrier as a general construction and by testing an agent-relative controlled-prediction candidate.  
**Important:** the first mortality-wrapper memory toy was exploratory. Confirmatory test S1 was specified in the project conversation before execution and then run without parameter changes.

---

## 1. Question Gate S must answer

Sandbox-M0 distinguishes:

\[
S_t=(Z_t,W_t,Y_t,R_t),
\]

full external physical state

\[
E_t=(W_t,Y_t,R_t),
\]

and the interface available to the controller

\[
B_t^{acc}=(Y_t,R_t).
\]

The unresolved question is whether the same object can simultaneously serve as:

1. a physically Markov state used by the joint bisimulation branch; and
2. the reference information relative to which an internal belief is supposed to have extra predictive content.

The answer is **not in general**.

---

# 2. Mathematical result A — Omniscient Clamp Collapse Lemma

## Assumptions

Let the full external state be \(E_t\), internal state \(Z_t\), and action \(A_t\). Assume standard controller/environment separation:

\[
P(E_{t+1}\mid E_t,Z_t,A_t)
=
P(E_{t+1}\mid E_t,A_t).
\]

That is, internal state influences the external environment only through the action channel being clamped.

Let an external diagnostic protocol set the complete future action sequence:

\[
do(A_{t:t+H-1}=u).
\]

## Lemma

For every finite horizon \(H\),

\[
\boxed{
E_{t+1:t+H}\perp Z_t
\mid E_t,do(A_{t:t+H-1}=u)
}
\]

and hence

\[
\boxed{
I(Z_t;E_{t+1:t+H}\mid E_t,U)=0.
}
\]

The same conclusion holds for any future variable \(F_H\) that is a measurable function of \(E_{t+1:t+H}\).

If \(C_t=\phi(Z_t,E_t)\) is any deterministic state factor, then

\[
\boxed{
I(C_t;F_H\mid E_t,U)=0.
}
\]

## Proof

After the action sequence is fixed, the external path probability factorizes as

\[
P(e_{t+1:t+H}\mid e_t,z_t,do(u))
=
\prod_{k=0}^{H-1}
P(e_{t+k+1}\mid e_{t+k},u_k).
\]

The right-hand side contains no \(z_t\). Therefore the conditional distribution of the full external future is independent of \(Z_t\). Conditional independence is preserved under deterministic functions of the future and under deterministic functions \(C_t=\phi(Z_t,E_t)\) once \(E_t\) is conditioned on. QED.

## Consequence for v1.5

If the symbol \(B_t\) in the v1.5 modelness branch is interpreted as the full external Markov state, then a physically internal Kalman/POMDP belief cannot be a positive control of action-clamped predictive relevance **by construction**.

This is a general no-go, not a Kalman-specific pathology.

---

# 3. Mathematical result B — Interface Non-Lumpability Lemma

Let

\[
B_t=g(E_t)
\]

be a projection of the full Markov state.

If there exist two physical states \(e,e'\) satisfying

\[
g(e)=g(e')=b
\]

but, for some fixed action \(a\),

\[
P(g(E_{t+1})\mid E_t=e,do(a))
\ne
P(g(E_{t+1})\mid E_t=e',do(a)),
\]

then the projected process on \(B\) is not strongly lumpable and cannot possess one transition kernel

\[
P(B_{t+1}\mid B_t,a)
\]

that represents the physical dynamics for every admissible distribution inside the block \(g^{-1}(b)\).

This is the standard strong-lumpability obstruction.

## Exact Sandbox-M0 witness

Take

\[
e=(W=0,Y=0,R=2),
\]

and

\[
e'=(W=1,Y=0,R=2).
\]

Both have

\[
B^{acc}=(Y,R)=(0,2).
\]

Under

\[
do(A=0),
\]

from \(e\) the action is correct and

\[
R_{t+1}=2
\]

with probability 1, while from \(e'\) it is incorrect and

\[
R_{t+1}=1
\]

with probability 1.

Therefore their transition laws over \(B^{acc}_{t+1}\) differ exactly. Thus:

\[
\boxed{B^{acc}\text{ is not a Markov/lumpable projection of }E.}
\]

---

# 4. What the two lemmas do — and do not — imply

They do **not** prove that an interface-relative predictive state is impossible.

A sufficiently rich internal state \(Z_t\), such as an exact POMDP belief state, can summarize history and restore predictive sufficiency for the observable process.

They do prove that v1.5 cannot silently use one ambiguous \(B\) for both roles:

\[
\boxed{
\text{full physical state}
\ne
\text{agent-accessible interface}
\ne
\text{predictive state representation}.
}
\]

Whether \((Z,B^{acc})\) is Markov must be **demonstrated for the particular system**; it cannot be assumed for reactive, random-memory, FF, RNN and GRU systems uniformly.

---

# 5. Status of the v1.5 modelness candidate

The current v1.5 expression

\[
P_H^{model}
=
I(C_t^\star;B_{t+1:t+H}\mid B_t,A_t)
\]

already failed the action-mediation analysis that motivated Sandbox-M0.

Gate S adds a second reason it cannot serve as a general modelness construction without new semantics:

- if \(B\) contains the full physical external state, internal belief is predictively redundant;
- if \(B=B^{acc}\), Markov closure required by the existing joint-factor branch is not guaranteed;
- using \(C^\star\) formed from a full physical state can leak latent \(W\) directly into the predictor rather than isolate physically internal knowledge.

Therefore Gate S records:

\[
\boxed{
P_H^{model}(C^\star,B)
\text{ from v1.5 is rejected as a general modelness carrier.}
}
\]

This does **not** reject the full IPVP architecture and does not introduce a replacement scalar.

---

# 6. Candidate diagnostic object after the rejection

The candidate retained for testing is a complete controlled predictive morph, not a scalar:

\[
\boxed{
\Psi_H(z,b,u)
=
P\!\left(
B^{acc}_{t+1:t+H}
\mid
Z_t=z,
B_t^{acc}=b,
do(A_{t:t+H-1}=u)
\right).
}
\]

The full object is the family

\[
\boxed{
\Psi(z,b)
=
\{\Psi_H(z,b,u)\}_{H,u}.
}
\]

A diagnostic equivalence relation may then be defined by

\[
z\equiv_{pred}z'
\iff
\Psi_H(z,b,u)=\Psi_H(z',b,u)
\quad
\forall b,u,H
\]

on supported conditions.

The scalar

\[
J_H^Z
=
I(Z_t;F_H\mid B_t^{acc},U)
\]

is retained only as a diagnostic projection of this structural object.

It is **not** promoted to a consciousness coordinate or final modelness measure.

---

# 7. Exploratory exact memory toy inside Sandbox-M0

A one-bit finite-memory controller was added for Gate-S exploration:

\[
Z_t=Y_{t-1},
\]

with native action remaining reactive:

\[
A_t=Y_t.
\]

Thus the memory bit does not drive native action.

Under the Sandbox-M0 open-loop action clamp and the already fixed evaluation protocol, exact rational calculations give conditional dependence between \(Z_t\) and the controlled accessible future at all preregistered horizons:

| Horizon | \(J_H^Z\) bits | exact \(Z\perp F_H\mid B^{acc},U\)? |
|---:|---:|---|
| 1 | 0.127517148631 | No |
| 2 | 0.127517148631 | No |
| 4 | 0.127517148631 | No |

Exact cross-product witnesses against conditional independence exist for every horizon.

### Caveat

The equality of the three values and the magnitude of the effect can be influenced by the Sandbox resource/mortality channel, because \(R_{t+1}\) itself carries information about the latent \(W_t\) under a fixed probe action.

Therefore this exploratory result was **not** accepted as the sole positive control for Gate S.

---

# 8. Confirmatory S1 — no resource, no death, no action shortcut

Before execution, the following S1 test was fixed in the project conversation:

- \(W_0\sim Bernoulli(1/2)\);
- latent transition:
  \[
  P(W_{t+1}=W_t)=3/4;
  \]
- observation channel:
  \[
  P(Y_t=W_t)=3/4;
  \]
- no mortality/resource state;
- actions have no effect;
- internal one-bit evidence state:
  \[
  Z_1:=Y_0;
  \]
- current interface is \(Y_1\);
- future target is \(Y_2\).

## Exact predeclared posterior difference

For \(Y_1=0\):

\[
P(W_1=0,1\mid Y_1=0,Z_1=0)
=
\left(\frac56,\frac16\right),
\]

while

\[
P(W_1=0,1\mid Y_1=0,Z_1=1)
=
\left(\frac9{14},\frac5{14}\right).
\]

## Exact predeclared future predictions

\[
\boxed{
P(Y_2=0,1\mid Y_1=0,Z_1=0)
=
\left(\frac7{12},\frac5{12}\right)
}
\]

versus

\[
\boxed{
P(Y_2=0,1\mid Y_1=0,Z_1=1)
=
\left(\frac{15}{28},\frac{13}{28}\right).
}
\]

The implementation reproduced all four fractions exactly.

The corresponding diagnostic information is

\[
I(Z_1;Y_2\mid Y_1)
=
0.001634755365178077\text{ bits}>0.
\]

## Omniscient negative control

Once the actual physical latent state \(W_1\) is conditioned on, the prediction is independent of \(Z_1\):

for \(W_1=0\),

\[
P(Y_2=0,1\mid W_1=0,Y_1,Z_1)
=
\left(\frac58,\frac38\right),
\]

and for \(W_1=1\),

\[
P(Y_2=0,1\mid W_1=1,Y_1,Z_1)
=
\left(\frac38,\frac58\right),
\]

for both values of \(Z_1\).

Thus S1 gives the exact pattern required by Gate S:

\[
\boxed{
\text{memory/evidence is predictive relative to interface}
}
\]

but

\[
\boxed{
\text{the same information is redundant relative to omniscient physical state}.
}
\]

**S1 result: PASS.**

---

# 9. Prior-art audit

The predictive mathematics exposed by Gate S is largely established prior art.

## 9.1 POMDP belief states — known result

A POMDP belief state is the posterior distribution over latent states conditioned on the action-observation history. It is a sufficient statistic for the history and converts the partially observed problem into a fully observed process on belief space.

**Status for IPVP:** known result. The distinction between latent physical state, current observation and history-summarizing belief is not new.

Relevant sources:

- Åström (1965), classic sufficient-statistic result for partially observed control.
- Smallwood & Sondik (1973), POMDP belief-state formulation.
- Modern overview: Chadès et al., *A primer on partially observable Markov decision processes (POMDPs)*, 2021, DOI `10.1111/2041-210X.13692`.

## 9.2 Predictive State Representations — very close prior art

Littman, Sutton & Singh formulate state using multi-step, **action-conditional predictions of future observations**. Singh, James & Rudary develop PSRs as predictions of observable outcomes of tests/experiments on controlled dynamical systems.

This is structurally extremely close to the family

\[
\Psi_H(z,b,u).
\]

**Status for IPVP:** the idea of action-conditioned observable predictive state is known and cannot be claimed as new.

Relevant sources:

- Littman, Sutton & Singh, *Predictive Representations of State*, NeurIPS 2001/2002.
- Singh, James & Rudary, *Predictive State Representations: A New Theory for Modeling Dynamical Systems*, UAI 2004.

## 9.3 Computational mechanics / epsilon-transducers — closest equivalence-class prior art

The epsilon-transducer extends causal-state ideas to input-output processes and constructs predictive states for stochastic mappings with inputs. Its causal equivalence is based on equality of conditional future-output distributions under input histories/futures.

This is especially close to an equivalence relation induced by the full controlled predictive morph.

**Status for IPVP:** predictive equivalence itself is prior art; using it to test whether a physically internal state variable realizes such a predictive statistic is an application/modification.

Relevant source:

- Barnett & Crutchfield, *Computational Mechanics of Input–Output Processes: Structured Transformations and the ε-Transducer*, Journal of Statistical Physics 2015, DOI `10.1007/s10955-015-1327-5`.

## 9.4 Lumpability / bisimulation — known obstruction

Strong lumpability asks whether a projection of a Markov chain remains Markov. The classic criterion requires states in the same aggregate block to have equal transition probabilities into every aggregate block.

MDP bisimulation and bisimulation metrics likewise aggregate Markov states according to transition/reward behavior.

**Status for IPVP:** the distinction between a valid Markov abstraction and a predictive representation for a partially observed process is standard theory, not new.

Relevant sources:

- Kemeny & Snell, classical lumpability criterion.
- Ferns, Panangaden & Precup, *Metrics for Finite Markov Decision Processes*, UAI 2004.

---

# 10. Novelty accounting after Gate S

## Known result

- belief states as sufficient statistics;
- action-conditioned predictive state representations;
- predictive equivalence of input-output histories;
- Markov lumpability / bisimulation requirements.

## Our application

Given an explicitly physical internal variable \(Z_t\), test whether it realizes nontrivial action-clamped predictive distinctions **relative to the physically available interface**, while the full physical state is used only to define the generative experiment.

## Our modification

Keep the full predictive morph/profile rather than immediately scalarizing it, and place it in a larger architecture where physical internal recurrence is evaluated independently.

## Possible novelty

Only the **assembly** may remain novel:

\[
\text{physical internal realization test}
+
\text{controlled predictive equivalence}
+
\text{separate physical recurrence/boundary branch}.
\]

No novelty claim is justified for the predictive-state mathematics itself.

---

# 11. Gate-S verdict

Procedural Gate S is resolved:

\[
\boxed{
\text{Gate S = RESOLVED}
}
\]

with the following decomposition:

\[
\boxed{
\text{v1.5 }P_H^{model}(C^\star,B)
=
\text{REJECTED AS GENERAL CARRIER}
}
\]

and

\[
\boxed{
\Psi=\{P(F_H\mid Z,B^{acc},do(U))\}_{H,U}
\text{ survives exact toy controls}
}
\]

but is **prior-art-adjacent and not yet canonicalized into the theory**.

DIB is therefore **not yet authorized as a scientific result**. The next abstraction-side task is to determine whether a predictive equivalence induced by \(\Psi\) is robust to required controls, especially an inert history tape, before connecting it to DIB.

The independent recurrence branch can proceed to Gates R/F without waiting for this canonicalization.

---

# 12. Next kill-test

The most important next counterexample for \(\Psi\) is the preregistered **inert history tape**.

A passive tape containing past observations will generally have predictive information about a persistent hidden environment even if it does not affect action or downstream computation.

Therefore the next question is deliberately not:

> “does the tape have predictive relevance?”

It is expected to.

The question is:

> can the full IPVP profile distinguish a passive predictive record from a causally integrated predictive state **without introducing a new post-hoc scalar**?

The intended separation is:

- predictive branch: both may carry predictive structure;
- recurrence/subject branch: passive tape should fail to participate in the required internal recurrent causal organization.

If that separation fails on exact finite controls, the architecture remains in danger even though Gate S itself is resolved.
