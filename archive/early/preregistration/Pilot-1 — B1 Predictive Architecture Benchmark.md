# Pilot-1 — B1 Predictive Architecture Benchmark

**Status:** preregistration for the first learned-architecture benchmark after Pilot-0.  
**Relation to theory:** experimental protocol only; does not modify ИПВП v1.5.  
**Relation to Pilot-0:** Pilot-0 and Sandbox-M0 remain frozen. B1 starts a new benchmark family because the M0 survival objective was analytically found to make the optimal MAP action reactive, so training on survival there would not test whether a learned representation uses history.

## 1. Research question

Can a learned recurrent representation distinguish itself from both a finite feed-forward history model and an untrained random recurrent reservoir on **controlled predictive organization**, while retaining the full multigranular recurrence-response profile rather than selecting a favorable factorization?

B1 is not a consciousness test.

## 2. Prior-art status

The following are not claimed as novel:

- POMDP belief states as sufficient statistics of history;
- predictive state representations and action-conditioned predictions of future observations;
- recurrent networks learning belief-like hidden states in partially observable tasks;
- random recurrent reservoirs / echo-state networks as nontrivial temporal baselines;
- feed-forward tapped-delay models as finite-history controls.

Relevant prior art includes Predictive State Representations, Recurrent Predictive State Policy Networks, reservoir computing / Echo State Networks, and empirical work showing trained recurrent hidden states can correlate with POMDP beliefs.

Possible project-specific contribution is only the **joint red-team protocol** that evaluates predictive organization and physically anchored multigranular recurrence separately under the same benchmark.

## 3. Why Sandbox-M0 is not used as the training objective

For the M0 parameters, direct optimization of native survival collapses to a reactive MAP policy: history changes the posterior probability over the latent state but not the optimal binary action in the relevant symmetric regime.

Therefore B1 does not alter M0 post hoc. It introduces a new, separately preregistered P1 benchmark in which history provably changes the Bayesian action.

## 4. P1 hidden-state environment

Latent state:

\[
W_t\in\{0,1\}.
\]

Transition:

\[
P(W_{t+1}=W_t)=\frac{15}{16}.
\]

Observation:

\[
Y_t\in\{0,1\},
\qquad
P(Y_t=W_t)=\frac58.
\]

Initial state:

\[
P(W_0=0)=P(W_0=1)=\frac12.
\]

Actions do not alter the latent/observation process. This isolates predictive representation from action mediation during training.

### Exact memory-necessity witness

For observation history

\[
Y_{0:2}=(0,0,1),
\]

the exact Bayesian posterior is

\[
P(W_2=1\mid 0,0,1)=\frac{11}{26}<\frac12.
\]

Therefore the Bayesian MAP action is 0 even though the current observation is 1.

Thus history is behaviorally relevant in P1 before any model is trained.

## 5. Prediction target

Primary training target is not latent-state classification and not survival.

For each time t, models predict the exact controlled-future observation probabilities

\[
P(Y_{t+h}=1\mid Y_{0:t}),
\qquad
h\in\{1,2,4\}.
\]

Because action does not alter \(W,Y\) in P1, these are equal to the open-loop controlled predictions under any fixed future action sequence. This is a simplified PSR-style prediction task.

The exact Bayesian filter supplies soft targets. Training minimizes mean binary cross-entropy against these exact probabilities.

## 6. Architectures

### 6.1 Exact Bayesian oracle

No learned parameters. Used only as reference.

### 6.2 Reactive baseline

Uses only current \(Y_t\), with prior reset to 1/2 at every step.

### 6.3 FF + delay

Physical dynamic state is a four-slot observation delay line:

\[
(Y_{t-3},Y_{t-2},Y_{t-1},Y_t).
\]

A feed-forward MLP maps this state to the three future-probability predictions. The transient MLP activation is not treated as recurrent physical state.

### 6.4 Random recurrent reservoir

Elman tanh RNN with hidden size 8.

- input and recurrent weights initialized once per seed;
- recurrent spectral radius fixed to 0.90;
- recurrent/input weights are frozen;
- only the linear predictive readout is trained.

This is intentionally a strong negative control: a random recurrent reservoir can preserve useful temporal history and must not be treated as a trivially non-predictive system.

### 6.5 Trained GRU

GRU with hidden size 8 plus the same three-output predictive readout. All parameters trained end-to-end on the same predictive objective.

## 7. Frozen data/training protocol

- sequence length: 48;
- prediction horizons: \(\{1,2,4\}\);
- delay length: 4;
- hidden size: 8;
- train sequences: 1024;
- validation sequences: 256;
- test sequences: 512;
- batch size: 128;
- epochs: 30 fixed; no early stopping;
- Adam learning rate: \(10^{-2}\);
- model seeds: \(\{11,23,37,41,53\}\);
- train data seed: 20260827;
- validation data seed: 20260828;
- test data seed: 20260829.

Validation data are generated but do not select hyperparameters or stopping time.

No architecture-specific tuning after results.

## 8. Predictive evaluation

### Primary diagnostic

Held-out Bernoulli KL divergence from model prediction to the exact Bayesian future-probability target, averaged over the three preregistered horizons.

Lower is better.

All five seed values are published.

### Belief probe

A deterministic ridge-linear probe maps frozen dynamic state to the exact Bayesian belief.

Held-out \(R^2\) is diagnostic only; it is not a theory coordinate.

### Predeclared random-vs-trained separation rule

Call predictive separation **complete** only if both conditions hold:

1. every trained-GRU seed has lower held-out KL than every random-reservoir seed;
2. every trained-GRU seed has higher belief-probe \(R^2\) than every random-reservoir seed.

No numerical margin is chosen after seeing results.

If complete separation fails, retain the full seed profiles; do not add a new post-hoc coordinate.

## 9. Downstream mortality evaluation

Training is prediction-only.

A separate fixed mortality evaluation uses the same action/resource rule as the earlier wrapper concept:

- resource starts at 2;
- correct MAP action resets resource to 2;
- wrong action decrements resource by 1;
- resource 0 means operational death.

The model's first-horizon future prediction is algebraically inverted to an estimate of current Bayesian belief, which defines the MAP action.

Reported diagnostics:

- survival to end of the fixed evaluation sequence;
- mean survival steps.

These metrics are downstream tests only and are not used for training or model selection.

## 10. Physical intervention anchor

Following Gate A1, B1 explicitly treats implementation-level dynamic state variables as anchored components of this benchmark implementation.

This is an experimental anchor, not a solution of the universal physical Anchor Problem.

### FF + delay

Physical state components are the four delay slots.

### Reservoir / GRU

Physical state components are the eight implementation hidden units.

Micro-intervention codebook:

\[
h_i\mapsto \operatorname{clip}(h_i\pm0.25,-1,1)
\]

with all other state variables and the next observation held fixed.

## 11. Frozen physical factorizations

For RNN/GRU:

### Fine

\[
\{0\}|\{1\}|\cdots|\{7\}.
\]

### Fixed pairs

\[
\{0,1\}|\{2,3\}|\{4,5\}|\{6,7\}.
\]

For FF delay:

### Fine

four individual delay slots.

### Fixed pairs

\[
\{0,1\}|\{2,3\}.
\]

No factorization is selected after seeing results.

## 12. Recurrence diagnostic

B1 does **not** estimate the v1.5 continuous directed-information capacity.

For every physical cut in both preregistered granularities it publishes a finite perturbation response profile:

- mean absolute response left-to-right;
- mean absolute response right-to-left;
- maximum response in each direction.

The profile is computed on 128 fixed held-out physical backgrounds with perturbation magnitude 0.25.

No `capacity > epsilon` threshold and no scalar summary is used for scientific classification.

This is an approximation-stage diagnostic calibrated by Pilot-0, not \(E_{int}^{cap}\).

## 13. Kill logic

B1 does not declare consciousness or a universal subject boundary.

Strong negative condition inherited from the project:

> if the random recurrent control and trained GRU remain practically indistinguishable in both predictive organization and recurrence structure, do not add another coordinate post hoc.

B1 operationalizes only the predictive part through the predeclared complete-separation rule. Recurrence remains a full profile.

If predictive separation is complete, the random-vs-trained kill condition is not triggered by B1 even if both recurrent architectures remain densely recurrent.

## 14. Outputs

Publish:

- exact benchmark contract;
- exact memory-necessity witness;
- reactive and Bayesian baselines;
- all five seed-wise predictive KL values;
- all five seed-wise belief-probe values;
- downstream mortality diagnostics;
- full fine- and pair-granularity perturbation cut profiles;
- no single ranking score.

## 15. Status rule

Runner returns one of:

- `PASS_PREDICTIVE_SEPARATION`;
- `NO_COMPLETE_PREDICTIVE_SEPARATION`.

Neither status is a validation or falsification of consciousness theory. It only decides whether trained recurrent predictive organization has separated cleanly from the strong random-recurrent baseline on this benchmark.
