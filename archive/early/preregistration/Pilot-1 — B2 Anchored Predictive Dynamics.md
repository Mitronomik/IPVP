# Pilot-1 — B2 Anchored Predictive Dynamics

**Status:** preregistration for a follow-up benchmark after B1.  
**Relation to theory:** diagnostic benchmark only; no new coordinate is added to ИПВП.  
**Relation to B1:** all B1 environment, architecture, seed, training, physical-unit, and perturbation choices are reused without retuning.

## 1. Motivation

B1 produced complete trained-GRU vs random-reservoir separation in held-out controlled-future prediction and belief decodability. It also retained full physical perturbation-response profiles rather than ranking architectures by a recurrence scalar.

However, raw perturbation magnitude is not the same as task-organized recurrence. A random reservoir may be strongly recurrent while its recurrent dynamics are poorly aligned with the predictive-state update required by the environment.

B2 therefore asks a narrower question:

> When the already-anchored physical hidden state is perturbed, does the system's **own predictive readout** evolve under one fixed observation step according to the exact Bayesian predictive-state update?

B2 is not a consciousness test and does not estimate \(E_{int}^{cap}\).

## 2. Prior-art status

Not novel:

- belief states and Bayesian filtering in POMDPs;
- trained RNN hidden states becoming belief-like;
- random/untrained recurrent networks retaining decodable state information;
- dynamical-systems analyses distinguishing trained belief-like dynamics from random recurrent embeddings;
- hidden-state perturbation as a causal diagnostic of recurrent computation.

Relevant prior art includes Lambrechts, Bolland & Ernst (2022) and Hennig et al. (2023), the latter explicitly reporting that random ESN/RNN states can support belief readout while trained RNNs more closely reproduce belief-like dynamics.

Possible project-specific contribution, if any, is only the combination of a known-environment exact Bayes update with the **same physically anchored single-unit intervention family already frozen in B1**. No novelty claim is made in B2.

## 3. Frozen dependencies from B1

Reuse exactly:

- \(P(W_{t+1}=W_t)=15/16\);
- \(P(Y_t=W_t)=5/8\);
- horizons \(\{1,2,4\}\);
- hidden size 8;
- FF delay length 4;
- model seeds \(\{11,23,37,41,53\}\);
- train/test data seeds;
- 30 epochs, Adam \(10^{-2}\);
- random-reservoir spectral radius 0.90;
- physical single-unit perturbation \(\pm0.25\) with clipping;
- first 128 held-out physical backgrounds.

No architecture-specific retuning is allowed.

## 4. Predictive-state coordinate used only for this diagnostic

The first B1 readout component predicts

\[
p_t=P(Y_{t+1}=1\mid \text{current model state}).
\]

Under the known P1 environment there is a one-to-one linear relation between the exact Bayesian belief \(b_t=P(W_t=1\mid Y_{0:t})\) and the exact one-step future observation probability:

\[
p_t=(1-\alpha)+(2\alpha-1)\left[\frac12+(b_t-\frac12)\rho\right],
\]

with

\[
\alpha=5/8,\qquad \rho=2(15/16)-1=7/8.
\]

Therefore each model prediction \(p_t\) induces a model-implied belief \(\tilde b_t\) by algebraic inversion. If inversion yields a value outside \([0,1]\), it is clipped to \([0,1]\); clip events are published.

This inversion is a diagnostic coordinate chart, not a theory-level representation claim.

## 5. One-step predictive-dynamics consistency

For a frozen physical state \(s_t\) and the actual next observation \(y_{t+1}\):

1. read the model's current one-step prediction \(p_t\);
2. invert it to model-implied belief \(\tilde b_t\);
3. compute the exact Bayesian update
   \[
   \tilde b_{t+1}^{Bayes}=B(\tilde b_t,y_{t+1});
   \]
4. convert that updated belief back to the exact expected one-step future prediction
   \[
   p_{t+1}^{Bayes};
   \]
5. advance the model's actual physical dynamic state by one step with the same fixed \(y_{t+1}\), obtaining its own \(p_{t+1}^{model}\);
6. record
   \[
   r=|p_{t+1}^{model}-p_{t+1}^{Bayes}|.
   \]

Lower residual means the model's predictive state evolves more consistently with the exact Bayesian predictive-state dynamics.

## 6. Natural-state profile

Compute \(r\) on the first 128 frozen held-out B1 physical backgrounds without hidden-state intervention.

Publish all 128 residuals per seed plus mean, median, 95th percentile, maximum, and inversion clip rate.

## 7. Anchored perturbation profile

For each frozen background, each physical implementation unit \(i\), and each sign \(\sigma\in\{-1,+1\}\), apply the same B1 intervention:

\[
h_i\mapsto \operatorname{clip}(h_i+\sigma 0.25,-1,1).
\]

For FF+delay the four delay slots are used exactly as in B1; for reservoir/GRU the eight implementation hidden units are used.

Then repeat the one-step consistency calculation above while holding the next observation fixed.

Publish:

- every per-background residual for every unit/sign probe;
- per-probe mean/median/q95/max;
- pooled residual profile;
- inversion clip rates.

No cut threshold and no new recurrence scalar is defined.

## 8. Predeclared GRU-vs-random separation rule

For each seed define:

- natural mean absolute predictive-dynamics residual;
- pooled anchored-perturbation mean absolute predictive-dynamics residual.

Call B2 **complete dynamics separation** only if both hold:

\[
\max_s \bar r^{natural}_{GRU,s}
<
\min_s \bar r^{natural}_{Random,s}
\]

and

\[
\max_s \bar r^{pert}_{GRU,s}
<
\min_s \bar r^{pert}_{Random,s}.
\]

No numerical margin is fitted after the result.

The means are benchmark summaries only. The scientific output remains the full seed × physical-probe residual profiles.

## 9. FF+delay status

FF+delay is retained as a nonrecurrent finite-history control and its complete profile is published, but it does not enter the GRU-vs-random status rule.

## 10. Interpretation constraints

A PASS means only:

> in this benchmark, trained GRU predictive dynamics are uniformly more Bayes-consistent than the strong random recurrent baseline, including after the already-anchored physical perturbations.

A PASS does **not** imply:

- consciousness;
- a universal modelness measure;
- a solution of the Anchor Problem;
- that larger raw recurrence response is better;
- that the GRU implements a unique physical belief variable.

If separation fails, retain the full profiles and do not add a new post-hoc coordinate.

## 11. Status values

Runner returns one of:

- `PASS_PREDICTIVE_DYNAMICS_SEPARATION`;
- `NO_COMPLETE_PREDICTIVE_DYNAMICS_SEPARATION`.
