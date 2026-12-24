# ИПВП — Decision Report после Pilot-0 / Pilot-1 и prior-art audit

**Дата:** 2026-08-27  
**Статус:** decision report; не является канонической версией теории и не заменяет v1.5.  
**Evidence cutoff:** локально воспроизведённые результаты до `pilot1-b3-v1`.  
**Канонический baseline:** «ИПВП — рабочая гипотеза проекта v1.5».  
**Назначение:** определить, какие конструкции v1.5 должны быть отвергнуты, сохранены, понижены в статусе или переформулированы до любого текста v1.6.

---

## 1. Executive decision

### Решение

**v1.6 имеет смысл писать, но только как post-pilot архитектурную ревизию, а не как усиление теории сознания.**

Pilot-0/1 не подтвердил психофизический мост и не приблизил эмпирическую область \(\Omega_C\) напрямую. Он сделал другую, более фундаментальную работу:

1. отверг исходный carrier modelness \(P_H^{model}(C^\star)\);
2. отделил physical Markov state от agent-accessible interface и predictive representation;
3. показал, что prediction, recurrence, subject-integrity и viability — разные объекты;
4. уничтожил простую конъюнкцию «prediction + recurrence»;
5. уничтожил binary all-cut connectivity как criterion subject integrity;
6. показал non-uniqueness predictive supports и необходимость сохранять их полное семейство;
7. показал factorization/basis dependence recurrence verdict;
8. показал, что physical intervention anchor блокирует чистую coordinate-подмену, но не решает physical granularity;
9. показал, что coarse-graining систематически может скрывать fault-line cuts;
10. получил сильное seed-wise различение trained GRU и random recurrent baseline одновременно по predictive organization и независимому temporal recurrence profile.

Поэтому программа **не уничтожена random-vs-trained kill-test**, но несколько центральных объектов v1.5 уже нельзя переносить в v1.6 без изменений.

---

## 2. Статус утверждений

### Математические / exact результаты Pilot-0

Следующие результаты следует считать математическими результатами внутри явно заданных finite models, а не эмпирическими фактами о сознании:

- action-clamp omniscient-collapse result;
- exact coin/inert controlled-prediction invariance;
- \(\mathcal D_K^{coin}\neq\mathcal D_K^{inert}\) в Sandbox-M0;
- dead × oscillator scope result;
- prediction/recurrence orthogonality controls;
- Frankenstein counterexample;
- weak-bridge counterexample;
- non-unique predictive-support counterexample;
- XOR joint-support result;
- F2 change-of-basis counterexample;
- A1 intervention-family non-equivalence;
- F3 physical-granularity flip;
- cut-deletion monotonicity under pure coarsening.

### Вычислительно-эмпирические результаты Pilot-1

B1/B2/B3 — benchmark observations на конкретной P1-среде, архитектурах, seeds и фиксированных probes:

- trained GRU полностью отделился от random reservoir по predictive KL и belief decodability;
- trained GRU полностью отделился от random reservoir по consistency of predictive-state dynamics;
- random reservoir имел более сильный immediate perturbation response;
- trained GRU имел существенно более высокий temporal retention perturbational response на fine и paired granularities.

Это **не теоремы** и не результаты о сознании.

### Физические гипотезы

Остаются гипотезами:

- что физически локальные вмешательства могут служить достаточным anchor для meaningful factorization;
- что conscious-relevant recurrence должна быть task/prediction-organized, а не просто высокой;
- что существует естественная физическая семья factorization/intervention scales.

### Психофизический постулат

Остаётся полностью непроверенным:

\[
\operatorname{Conscious}(S,t)\iff \Gamma(S,t)\in\Omega_C.
\]

Ни Pilot-0, ни Pilot-1 не дают основания считать существование или геометрию \(\Omega_C\) установленными.

---

## 3. Решения по объектам v1.5

| Объект v1.5 | Решение | Причина |
|---|---|---|
| separation \(\kappa / \Xi_{\rm diag} / \Pi_{\rm pot}\) | **KEEP** | пережила все tests; критична для причинной интерпретации |
| \(\mathcal D_K\) causal death | **KEEP AS CANDIDATE / QUARANTINE** | exact и вычислима, но scope- и representation-sensitive |
| \(V_T^{nat}\) через \(\mathcal D_K\) | **KEEP AS DIAGNOSTIC** | полезный profile, но не anchor-free |
| \(C^\star\) joint bisimulation | **KEEP AS ANCHOR-RELATIVE CAUSAL ABSTRACTION** | стандартная causal abstraction; больше не carrier modelness |
| \(H(C^\star\mid B)\) | **KEEP UNIT TEST ONLY** | подтверждена description dependence |
| \(P_H^{model}(C^\star)\) | **REJECT** | Gate S: incompatible roles full Markov state vs accessible interface; action mediation |
| controlled predictive morph | **KEEP AS PRIMARY PREDICTIVE DIAGNOSTIC** | coin/action-RNG invariance; B1/B2 operational success |
| minimal predictive-support family | **KEEP AS PROFILE, NOT SUBJECT RULE** | X4/X5/X6: useful, but non-unique and synergy-sensitive |
| conditional DIB over \(C^\star\) | **SUSPEND / REBASE REQUIRED** | carrier semantics changed; predictive-rate-distortion prior art is strong |
| \(E_{\rm int}^{cap}\) as one fundamental coordinate | **NOT VALIDATED; DO NOT CLAIM** | finite probes ≠ directed-info capacity; factorization instability |
| finite \(E^{probe}\) | **KEEP AS ESTIMATOR/CONTROL DIAGNOSTIC** | exact FF/reciprocal controls; useful but weak-bridge/binary failures |
| single-scale recurrence verdict | **REJECT** | F3/MG1 |
| binary all-cut \(>0\) subject integrity | **REJECT** | X3 weak bridge |
| ANY/ALL over predictive supports | **REJECT** | X5 |
| multigranular recurrence profile | **KEEP AS PRIMARY PILOT OBJECT** | MG1: no post-hoc scale selection |
| \(P(\pi\mid\mathcal D)\) | **REMOVE FROM ACTIVE COMPUTATION** | prior/likelihood absent |
| subject boundary | **OPEN** | Anchor Problem remains |
| psychophysical \(\Omega_C\) | **KEEP AS UNTESTED POSTULATE** | untouched by pilot |
| content-of-experience hypothesis | **DEFER** | not part of pilot and now depends on predictive-branch rewrite |

---

## 4. Главные отрицательные результаты

### 4.1. Исходный modelness carrier отвергнут

v1.5 пыталась измерять predictive modelness через \(C^\star\) и \(B\). Gate S показал, что одна переменная \(B\) не может без дополнительной семантики одновременно играть роль полного физического Markov-state и agent-accessible interface.

Если conditioning включает полный внешний Markov-state, belief становится предиктивно избыточным при open-loop action clamp. Если conditioning ограничен доступным интерфейсом, projected state не обязан быть Markov.

**Decision:** predictive branch должна быть agent-relative относительно физически доступного интерфейса, но generative physical dynamics задаётся на полном physical Markov-state.

---

### 4.2. \(\mathcal D_K\) не является anchor-free

В Sandbox-M0 external process inert/explicit coin совпадает exact, но \(\mathcal D_K\) различается. Dead × autonomous oscillator также меняет результат causal death.

Это не обязательно логическая ошибка определения: если scope включает oscillator, причинный процесс действительно продолжается. Но это означает:

\[
\mathcal D_K=\mathcal D_K(K^\kappa;\text{chosen physical scope}).
\]

Следовательно, фраза «viability anchor выводится из \(K^\kappa\), поэтому не является независимым anchor choice» должна быть ослаблена. Он не является независимым *математическим* выбором после фиксации \(K^\kappa\), но наследует физический scope/factorization.

**Decision:** не использовать \(\mathcal D_K\) как доказанную универсальную семантику смерти; не давать ему автоматически определять predictive relevance.

---

### 4.3. Prediction + recurrence не связывают субъекта

Frankenstein:

\[
\text{predictive tape}\times\text{independent recurrent LFSR}
\]

имеет одновременно predictive relevance и recurrence, но в разных физических подсистемах.

**Decision:** никакой criterion вида

\[
J>0\land E>0
\]

не допускается.

---

### 4.4. Ненулевая связь через cuts не решает binding

Weak bridge с \(\varepsilon>0\) делает все cuts формально connected при сколь угодно малой связи.

**Decision:** запрещено вводить post-hoc threshold \(E>\epsilon\). Binary connectivity / all-cut \(>0\) отвергнута как sufficient subject rule.

---

### 4.5. Predictive support может быть не единственным

При redundant copies возникают несколько inclusion-minimal sufficient supports. В hybrid configuration некоторые из них recurrent, другие нет.

**Decision:** сохранять полную семью \(\mathcal Q_{\rm pred}\). Запрещены post-hoc `ANY`/`ALL` правила.

---

### 4.6. Factorization действительно способна перевернуть recurrence verdict

F2: invertible change of state coordinates меняет apparent predictive support и recurrence, сохраняя whole process.

A1: эта атака блокируется, если transported physical interventions сохраняются как те же физические действия; coordinate-wise interventions в новом базисе — другой эксперимент.

F3: даже после фиксации реальных physical latches и micro-interventions разумное coarse grouping может скрыть one-way appendages и перевернуть verdict.

MG1: для binary all-cut criterion coarsening удаляет cuts; поэтому fine PASS не может стать coarse FAIL, но fine FAIL легко становится coarse PASS.

**Decision:** никакого «лучшего масштаба». Первичен полный multigranular profile на заранее заданной физической family.

---

## 5. Главные положительные результаты

### 5.1. Controlled predictive experiment прошёл coin/action mediation

Open-loop action clamp уничтожил ложную predictive relevance explicit RNG, сохранив prediction у history/belief-like states.

Это поддерживает causal design predictive experiment, хотя сама идея action-conditioned prediction давно известна.

---

### 5.2. Prediction и recurrence действительно ортогональны

Exact controls реализовали разные квадранты:

- identity/reset: low prediction, low recurrence;
- history/shift: prediction without recurrence;
- LFSR: recurrence without external prediction;
- integrated finite controller: prediction + recurrence в выбранной anchored hardware factorization.

Это подтверждает полезность разделения двух computational branches.

---

### 5.3. Predictive-support machinery пережила redundancy и synergy

Support finder:

- исключает irrelevant weak-bridge LFSR;
- сохраняет все multiple minimal supports;
- обнаруживает XOR joint support при нулевой marginal relevance каждого бита.

Это подтверждает методологию полного structural profile, но не является новым информационно-теоретическим результатом.

---

### 5.4. Random-vs-trained kill-test пока не уничтожил программу

B1:

- trained GRU полностью отделился от random reservoir по held-out predictive KL;
- trained GRU полностью отделился по belief \(R^2\);
- downstream survival приблизился к Bayesian oracle.

B2:

- trained GRU полностью отделился от random reservoir по consistency of learned predictive dynamics на natural states;
- separation сохранилась после anchored physical perturbations.

B3:

- random reservoir сильнее по immediate perturbational response;
- trained GRU значительно лучше удерживает perturbation response во времени;
- separation сохраняется на fine и paired granularities.

Следовательно random recurrence и trained predictive recurrence **не совпали одновременно по predictive organization и recurrence dynamics**.

Это важный survival result программы, но не novelty claim и не consciousness result.

---

## 6. Prior-art audit

### 6.1. Information Bottleneck / DIB / conditional IB

**Известно:** Information Bottleneck формализует compression–relevance trade-off (Tishby, Pereira & Bialek, 1999). Deterministic IB заменяет compression mutual information на entropy и приводит к hard clustering (Strouse & Schwab, 2017). Conditional Information Bottleneck существовал задолго до ИПВП (Gondek & Hofmann, 2004).

**Следствие:** DIB, conditional relevance, Pareto trade-offs и hard partitions не являются новизной ИПВП.

**Для v1.6:** текущий DIB branch нельзя просто переносить, потому что carrier \(C^\star\) перестал быть predictive-state object. Любое восстановление DIB следует позиционировать как application predictive/conditional rate-distortion, а не фундаментальную новую меру.

**Verdict:** known result; current ИПВП application needs redesign.

---

### 6.2. Predictive information / predictive rate-distortion

Predictive information и predictive rate-distortion исследуют, какую часть past/state сохранять ради future prediction. Marzen & Crutchfield показали связь predictive rate-distortion с causal states.

**Следствие:** идея «структура representation определяется тем, какие различия важны для будущего» имеет сильный prior art.

**Verdict:** known principle; no novelty claim.

---

### 6.3. Predictive State Representations и computational mechanics

PSR определяет state через multi-step action-conditional predictions future observations. Computational mechanics строит minimal optimal predictive causal states; \(\epsilon\)-transducer расширяет это на input-output processes.

Controlled predictive morph ИПВП:

\[
P(F_H\mid Z_t,B_t^{acc},do(U))
\]

находится очень близко к этой семье идей.

**Что наше:** physical internal variables и hard action-clamp используются как diagnostic test of whether a concrete physical subsystem realizes predictive structure; затем это сопоставляется с separate recurrence/factorization branch.

**Verdict:** mathematics known; application/modification.

---

### 6.4. Bisimulation, lumpability, MDP/RL state abstraction

Lumpability, probabilistic bisimulation, state aggregation, bisimulation metrics, DeepMDP и DBC уже формализуют behavioral equivalence и task-relevant state abstraction.

\(C^\star\) — application этого класса идей к заранее определённой native/interventional causal signature.

**Verdict:** known mathematics; not novelty.

---

### 6.5. Directed information, feedback capacity, causal information flow

Massey introduced directed information for feedback systems. Tatikonda–Mitter characterized feedback channel capacity using directed information. Ay–Polani define intervention-based causal information flow. Empowerment defines information-theoretic actuation-channel capacity.

**Следствие:** interventional channel capacity, directional information flow and causal-control capacity are established ideas.

**Возможная модификация ИПВП:** symmetric/min-of-directions profile across internal physical cuts under fixed intervention families, used as a subject-recurrence diagnostic.

**Verdict:** components known; specific assembly/application only.

---

### 6.6. Viability theory и semantic information

Viability kernels/capture basins are standard control-theoretic concepts (Aubin and successors).

More importantly, Kolchinsky & Wolpert (2018) define semantic information as information about the environment that is causally necessary to maintain a system's existence, using interventions and a viability criterion.

Это очень близкий conceptual neighbor к идее ИПВП «predictive significance grounded through persistence/viability».

**Следствие:** coupling information relevance to self-maintenance/viability cannot be claimed as a broad novelty.

**Отличие:** \(\mathcal D_K\) tries to derive the failure/death set from closed native dynamics instead of choosing a viability function externally.

**Verdict:** viability grounding known; \(\mathcal D_K\) semantic construction remains possible novelty candidate, but currently unstable.

---

### 6.7. \(\mathcal D_K\) causal death

В этом audit не найден прямой prior construction with the exact semantic definition:

- closed class;
- all states in class have identical next-state law;
- union interpreted as intrinsic causal death;
- used to define native survival horizon.

Но математические ingredients are standard Markov-chain closed classes, absorbing/recurrent classes and lumpability/equivalence.

**Decision on novelty:** only **possible novelty**, and only semantic/application novelty. Не заявлять новую Markov theorem.

**Research risk:** coin/inert and appendage tests already show scope sensitivity.

---

### 6.8. Markov boundaries, redundancy, synergy / PID

Minimal predictive supports are close to conditional Markov boundaries / minimal sufficient feature sets. Multiple Markov boundaries are a known phenomenon (Statnikov et al., 2013).

XOR synergy is canonical multivariate information structure; Partial Information Decomposition was developed explicitly to separate redundancy, unique information and synergy (Williams & Beer, 2010).

**Следствие:** X4–X6 validate implementation methodology, not new theory.

**Verdict:** known structures; our contribution is adversarial control design and refusal to collapse family to a selected support.

---

### 6.9. IIT, partition irreducibility, ΦID

IIT explicitly treats consciousness in terms of intrinsic cause-effect power and irreducibility under partitions. IIT 4.0 is already substrate-general over candidate physical units. ΦID decomposes multivariate information dynamics and shows that aggregate integration measures mix distinct information modes.

**Следствие:** «one subject requires irreducibility across parts» and «integration is not one simple scalar phenomenon» are not novel.

X1–X5 are useful primarily because they prevent ИПВП from quietly rediscovering a weak IIT-like minimum-cut or connectivity criterion.

**Verdict:** strong prior art; no novelty claim for generic integration/irreducibility.

---

### 6.10. Multiscale causation / causal emergence

Hoel, Albantakis & Tononi showed that causal-information measures can change with scale and can peak at macro levels. Marshall et al. explicitly study black-box elements across spatiotemporal scales.

This directly overlaps F3/MG1's central lesson: causal/recurrent verdicts depend on granularity.

**Difference:** MG1's Cut-Deletion Monotonicity is a property of our particular binary all-cut diagnostic; the general multiscale problem is known.

**Verdict:** prior art strong; MG1 is methodological specialization.

---

### 6.11. Causal representation learning and intervention anchoring

Interventional causal representation learning shows that interventions can identify latent causal factors under suitable assumptions, sometimes up to permutation/scaling or block transformations.

A1's conclusion — observational coordinate equivalence is insufficient, physical intervention semantics can anchor latent components — fits this literature well.

**Verdict:** known general principle; A1 is project-specific application.

---

### 6.12. State-space coordinate non-uniqueness / control theory

Similarity transforms produce different state coordinates for the same state-space system while preserving input-output dynamics. This is standard control theory.

F2 therefore should not be framed as a new theorem; its contribution is diagnostic: any ИПВП metric that treats arbitrary hidden-vector coordinates as physical components is invalid.

**Verdict:** standard result + important application.

---

### 6.13. Random reservoirs vs trained RNN belief dynamics

Hennig et al. (2023) is especially close to B1/B2. They report that untrained/random RNNs or echo-state-like models can support value estimation, belief readout and hidden-state decoding, while trained RNNs uniquely display belief-like dynamics.

Rivkind & Barak (2017) and broader trained-RNN dynamics literature already show that learning reorganizes recurrent dynamics.

**Следствие:** the qualitative conclusion

\[
\text{random recurrence can encode task information but training organizes dynamics}
\]

is not novel.

**What may be distinctive in ИПВП:** the exact benchmark couples:
- random reservoir vs trained GRU;
- future-prediction objective;
- anchored off-manifold physical perturbations;
- multigranular cut × horizon profiles;
- preregistered kill logic.

**Verdict:** general scientific result known; benchmark protocol/application potentially publishable if broadened and replicated.

---

### 6.14. Recurrent Processing Theory and consciousness

Lamme's recurrent-processing theory long predates ИПВП and explicitly argues that recurrent cortical processing, not mere feed-forward sweep, is crucial to visual awareness.

**Следствие:** recurrence as a psychophysical necessity is not novel.

**Verdict:** strong conceptual prior art.

---

### 6.15. Predictive-processing / active-inference theories of consciousness

Predictive Processing, Active Inference and FEP-based consciousness proposals explicitly emphasize internal generative models, prediction and inference; some tie these to autonomy and self-maintaining boundaries.

**Следствие:** internal predictive model + self-maintenance as a broad consciousness idea is not novel.

**Verdict:** strong conceptual prior art.

---

### 6.16. Markov blankets and subject boundaries

There is an extensive literature proposing Markov blankets as autonomy/system boundaries, plus explicit criticism that Markov blankets alone do not demarcate the boundaries of the mind.

Это почти прямой warning для Anchor Problem: a statistical conditional-independence boundary is not automatically a psychophysical subject boundary.

**Verdict:** do not replace current open subject-boundary problem with “just use a Markov blanket”.

---

### 6.17. PCI and perturbational consciousness measures

PCI perturbs cortex with TMS and quantifies the resulting distributed, differentiated activity; it has been validated across wakefulness, sleep, anesthesia and disorders of consciousness.

Это остаётся обязательным future biological benchmark, но B3 perturbation-response profile should not be described as a new PCI or direct analog of consciousness.

**Verdict:** strong empirical prior art; future comparison required.

---

### 6.18. Current theory-testing methodology in consciousness science

A large preregistered adversarial collaboration directly tested IIT vs GNWT, and current 2026 work continues adversarial comparison among major consciousness theories.

**Следствие:** adversarial preregistration is contemporary best practice, not itself novelty; however, it strengthens the methodological credibility of the ИПВП program.

---

## 7. Revised novelty map

### Clearly not novel

- IB / DIB / conditional IB;
- predictive information and predictive rate-distortion;
- PSR / causal states / \(\epsilon\)-transducers;
- bisimulation / lumpability / state abstraction / DeepMDP / DBC;
- directed information / causal information flow / feedback capacity;
- empowerment / channel-capacity notions of control;
- viability theory;
- Markov boundaries and multiple boundaries;
- redundancy/synergy/PID;
- partition irreducibility / IIT;
- multiscale causal emergence;
- similarity-transform ambiguity;
- interventions as causal-variable anchors;
- recurrence as consciousness-relevant mechanism;
- predictive/generative models as consciousness-relevant mechanism;
- random reservoir vs trained RNN distinction in belief-like dynamics.

### Наше применение / модификация

- mandatory separation native / diagnostic / potential;
- full future action-clamp specifically as coin/action-mediation unit test;
- explicit inert vs explicit coin equivalence pair;
- exact Frankenstein + weak-bridge + redundant-copy + XOR adversarial suite;
- co-localization analysis using full minimal predictive-support family rather than one selected support;
- intervention-anchored factorization testing;
- complete multigranular recurrence profile with no scale selection;
- random-vs-trained benchmark requiring simultaneous predictive and recurrence separation;
- B2 anchored off-manifold predictive-dynamics test;
- B3 full cut × horizon perturbation response profile.

### Возможная новизна

#### 1. \(\mathcal D_K\) as semantic causal-death candidate
Possible novelty, low confidence. Mathematical pieces known; semantic use appears unusual. Needs dedicated ALife/prior-art audit before any novelty claim.

#### 2. Whole adversarial assembly
The specific combination

\[
\text{action-clamped predictive support family}
+
\text{physically anchored multigranular recurrence profile}
+
\text{native viability diagnostics}
+
\text{subject-boundary uncertainty}
\]

inside a substrate-neutral psychophysical research program may be distinctive.

This is **synthesis/methodology novelty**, not a new information-theoretic theorem.

#### 3. Benchmark protocol
The exact suite of invariance and falsification controls may be a methodological contribution if shown useful on broader systems and independently replicated.

### Claims to remove from novelty section

- generic model-vs-readable-state distinction;
- generic factorization sensitivity;
- generic prediction+recurrence idea;
- generic subject irreducibility;
- generic multiscale integration.

All have substantial prior art.

---

## 8. Proposed architecture for v1.6

v1.6 should not patch v1.5 by replacing one scalar with another.

### 8.1. Physical semantics layer

Explicitly distinguish:

\[
S_t=(Z_t,E_t)
\]

full physical Markov state,

\[
B_t^{acc}
\]

physically accessible interface,

and

\[
\mathfrak G_{\rm phys},\Xi_{\rm phys}
\]

predeclared physical factorization/intervention anchors.

Anchor Problem remains explicit.

---

### 8.2. Causal abstraction branch

Retain \(C^\star\) only as anchor-relative native/diagnostic causal abstraction.

Do not call \(C^\star\) the internal predictive state.

Do not derive modelness from \(C^\star\) without a new validated construction.

---

### 8.3. Predictive branch

Primary object:

\[
\Psi_H(z,b,u)
=
P(F_H\mid Z_t=z,B_t^{acc}=b,do(U=u)).
\]

Primary localization object:

\[
\mathcal Q_{\rm pred}
=
\{\text{all inclusion-minimal predictive supports}\}.
\]

Rules:

- preserve all supports;
- allow joint/synergistic supports;
- no ANY/ALL recurrent selection;
- no scalar modelness required.

---

### 8.4. Abstraction/compression branch

Current conditional DIB over \(C^\star\) should be marked **DEFERRED**.

If restored, it must be re-derived over the corrected controlled-prediction experiment and audited explicitly against predictive rate-distortion / causal-state literature before becoming canonical.

---

### 8.5. Recurrence branch

Do not promote finite \(E^{probe}\) or B3 retention to \(E_{\rm int}^{cap}\).

Primary pilot object becomes a full anchor-relative family:

\[
\mathfrak R
=
\{
R_{\mathcal G,\pi,\rightarrow/\leftarrow,T}
\}_{\mathcal G\in\mathfrak G_{\rm pre}}.
\]

This records:
- physical granularity;
- cut;
- direction;
- horizon;
- intervention response/channel profile.

No chosen best scale.

\(E_{\rm int}^{cap}\) remains an aspirational theoretical candidate requiring a well-posed intervention class and further tests.

---

### 8.6. Subject integrity

Status: **OPEN**.

Known failures:
- prediction + recurrence conjunction;
- existence of some recurrent cut;
- all cuts nonzero;
- strong connectivity alone;
- ANY recurrent predictive support;
- ALL recurrent predictive supports;
- best coarse scale.

v1.6 should not claim a subject-boundary solution.

---

### 8.7. Viability

Retain:

\[
\mathcal D_K,\quad V_T^{nat}
\]

only as candidate diagnostics with explicit scope/factorization dependence.

The predictive branch must not depend on \(\mathcal D_K\) being correct.

---

### 8.8. Psychophysical layer

Keep only as explicit hypothesis:

> conscious systems may occupy a restricted region of a richer physical profile space involving predictive organization and physically recurrent organization.

Do **not** say Pilot-1 supports consciousness in GRUs.

No threshold, ranking or \(\Omega_C\) is justified.

---

## 9. What v1.6 must explicitly add to “Rejected / suspended”

1. \(P_H^{model}(C^\star)\) — rejected as general modelness carrier.
2. statistical conditioning on future native actions as mediation fix — rejected.
3. binary `J>0 AND E>0` subject criterion — rejected.
4. binary all-cut `capacity>0` subject criterion — rejected.
5. epsilon threshold introduced after weak-bridge failure — prohibited.
6. selecting one predictive support post hoc — rejected.
7. ANY/ALL recurrence rule over multiple supports — rejected.
8. arbitrary hidden-coordinate factorization — rejected without physical intervention anchor.
9. single-scale recurrence verdict — rejected.
10. selecting the best passing coarse granularity — rejected.
11. \(P(\pi|\mathcal D)\) as active posterior before prior/likelihood — suspended.
12. current conditional-DIB carrier — suspended pending re-derivation.
13. interpreting larger recurrence amplitude as “more consciousness” — unsupported and contradicted as an ordering heuristic by B3.

---

## 10. What survived strongly enough to keep

1. adversarial preregistration methodology;
2. native / diagnostic / potential separation;
3. full-profile-first principle;
4. physical intervention semantics as part of Anchor;
5. controlled future action clamp;
6. prediction vs recurrence branch separation;
7. need for explicit negative controls;
8. factorization robustness requirement — now strengthened to multigranular profiles;
9. substrate-neutrality as a psychophysical aspiration, not arbitrary coordinate invariance;
10. random-vs-trained kill-test as a useful benchmark;
11. explicit refusal to infer consciousness from any one diagnostic.

---

## 11. Remaining blockers before a mature v1.6 research program

### Critical

- natural physical factorization remains unresolved;
- \(\Xi_{\rm diag}\) remains an anchor;
- subject boundary has no rule;
- \(\mathcal D_K\) has unresolved scope sensitivity;
- DIB branch is no longer canonically attached to a validated predictive carrier;
- directed-information \(E_{\rm int}^{cap}\) remains unvalidated on continuous systems.

### Important

- literal Kalman/LQG benchmark from v1.5 has not been run; Bayesian oracle covers the conceptual belief-state role but is not the same model;
- DBC-like agent remains untested;
- active external memory vs inert history comparison at neural benchmark scale remains open;
- no biological or PCI comparison yet;
- no independent external replication beyond local reproduction of the same code/protocol.

---

## 12. Decision on v1.6

### GO — with constraints

A v1.6 document is justified **now** if its purpose is:

> record the post-pilot surviving architecture and explicit no-go results.

It is **not** justified if its purpose is:

> claim that ИПВП is now a validated theory of consciousness.

Recommended title/status:

**«ИПВП — рабочая гипотеза проекта v1.6: post-pilot архитектура и открытые anchors»**

The first paragraph should state that Pilot-0/1:
- rejected several v1.5 constructions;
- preserved a substrate-neutral research program;
- did not test the psychophysical bridge.

---

## 13. Recommended next sequence

1. Freeze this Decision Report as a project source.
2. Draft v1.6 strictly from:
   - v1.5,
   - Sandbox-M0,
   - this report,
   - explicit pilot results.
3. In v1.6, mark prior-art status beside every active construction.
4. Do not reintroduce DIB until a separate DIB re-derivation gate.
5. Do not invent subject-boundary scalar.
6. Next empirical expansion after v1.6:
   - literal Kalman/LQG;
   - DBC-like representation;
   - GRU + inert tape vs causally active external memory;
   - larger random/trained recurrent ensembles;
   - eventually PCI/TMS biological comparison.

---

## 14. Bottom-line assessment

### Что уничтожено

\[
P_H^{model}(C^\star),
\quad
\text{naive prediction+recurrence conjunction},
\quad
\text{binary connectivity subject gate},
\quad
\text{single-scale recurrence verdict}.
\]

### Что пережило

\[
\text{controlled predictive organization}
\]

and

\[
\text{physically anchored multigranular recurrent dynamics}
\]

as **separate structural profiles**.

### Что Pilot-1 добавил

Training can organize a recurrent state so that both its predictions and its state-update dynamics are much closer to the correct latent belief process than a random recurrent reservoir, while raw recurrence strength alone does not track this organization.

### Что всё ещё отсутствует

Никакой полученный результат не показывает, что trained GRU сознательна, что random reservoir несознателен, или что найден критерий феноменального опыта.

### Главный научный результат текущей фазы

ИПВП стала существенно более falsifiable:

> уже известен широкий класс систем, которые нельзя принять за положительный случай только из-за prediction, memory, recurrence, integration, synergy, connectivity, viability или их простой конъюнкции.

Это является сильным прогрессом исследовательской программы, но не подтверждением её психофизической гипотезы.

---

# Prior-art references audited

1. Tishby N., Pereira F.C., Bialek W. **The Information Bottleneck Method**. Allerton, 1999.
2. Strouse D.J., Schwab D.J. **The Deterministic Information Bottleneck**. Neural Computation 29, 2017. DOI: 10.1162/NECO_a_00961.
3. Gondek D., Hofmann T. **Conditional Information Bottleneck Clustering**, 2004.
4. Littman M.L., Sutton R.S., Singh S. **Predictive Representations of State**. NeurIPS, 2001.
5. Barnett N., Crutchfield J.P. **Computational Mechanics of Input–Output Processes: The ε-Transducer**. J. Stat. Phys., 2015. DOI: 10.1007/s10955-015-1327-5.
6. Marzen S.E., Crutchfield J.P. **Predictive Rate-Distortion for Infinite-Order Markov Processes**. J. Stat. Phys. 163, 2016. DOI: 10.1007/s10955-016-1520-1.
7. Givan R., Dean T., Greig M. **Equivalence notions and model minimization in MDPs**. Artificial Intelligence 147, 2003. DOI: 10.1016/S0004-3702(02)00376-4.
8. Ferns N., Panangaden P., Precup D. **Metrics for Finite Markov Decision Processes**. UAI, 2004.
9. Gelada C. et al. **DeepMDP**. ICML, 2019.
10. Zhang A. et al. **Learning Invariant Representations for RL without Reconstruction / Deep Bisimulation for Control**. ICLR, 2021.
11. Massey J.L. **Causality, Feedback and Directed Information**. ISITA, 1990.
12. Tatikonda S., Mitter S. **The Capacity of Channels with Feedback**. IEEE TIT 55, 2009. DOI: 10.1109/TIT.2008.2008147.
13. Ay N., Polani D. **Information Flows in Causal Networks**. Advances in Complex Systems 11, 2008. DOI: 10.1142/S0219525908001465.
14. Klyubin A.S., Polani D., Nehaniv C.L. **Empowerment: a universal agent-centric measure of control**. CEC, 2005. DOI: 10.1109/CEC.2005.1554676.
15. Aubin J.-P. et al. **Viability Theory / viability kernels and capture basins**.
16. Kolchinsky A., Wolpert D.H. **Semantic information, autonomous agency and nonequilibrium statistical physics**. Interface Focus, 2018.
17. Statnikov A. et al. **Algorithms for Discovery of Multiple Markov Boundaries**. JMLR 14, 2013.
18. Williams P.L., Beer R.D. **Nonnegative Decomposition of Multivariate Information**, 2010.
19. Albantakis L. et al. **Integrated Information Theory (IIT) 4.0**. PLoS Comput Biol 19, 2023. DOI: 10.1371/journal.pcbi.1011465.
20. Mediano P.A.M. et al. **Integrated Information Decomposition (ΦID)**, 2021.
21. Hoel E.P., Albantakis L., Tononi G. **Quantifying causal emergence shows that macro can beat micro**. PNAS 110, 2013. DOI: 10.1073/pnas.1314922110.
22. Marshall W., Albantakis L., Tononi G. **Black-boxing and cause-effect power**. PLoS Comput Biol 14, 2018. DOI: 10.1371/journal.pcbi.1006114.
23. Ahuja K. et al. **Interventional Causal Representation Learning**. ICML, 2023.
24. Rivkind A., Barak O. **Local Dynamics in Trained Recurrent Neural Networks**. PRL 118, 2017. DOI: 10.1103/PhysRevLett.118.258101.
25. Hennig J.A. et al. **Emergence of belief-like representations through reinforcement learning**. PLoS Comput Biol 19, 2023. DOI: 10.1371/journal.pcbi.1011067.
26. Lamme V.A.F. **Why visual attention and awareness are different**. Trends Cogn Sci 7, 2003. DOI: 10.1016/S1364-6613(02)00013-X.
27. Lamme V.A.F. **Towards a true neural stance on consciousness**. Trends Cogn Sci 10, 2006. DOI: 10.1016/j.tics.2006.09.001.
28. Seth A.K., Bayne T. **Theories of consciousness**. Nat Rev Neurosci 23, 2022. DOI: 10.1038/s41583-022-00587-4.
29. Casali A.G. et al. **A theoretically based index of consciousness independent of sensory processing and behavior**. Sci Transl Med 5, 2013. DOI: 10.1126/scitranslmed.3006294.
30. Casarotto S. et al. **Stratification of unresponsive patients by an independently validated index of brain complexity**. Ann Neurol 80, 2016. DOI: 10.1002/ana.24779.
31. Kirchhoff / Friston-related Markov-blanket literature on autonomy and system boundaries; plus Bruineberg et al. and Menary & Gillett critiques of using Markov blankets to demarcate minds.
32. Adversarial collaboration: **Adversarial testing of global neuronal workspace and integrated information theories of consciousness**, Nature, 2025.
33. Corcoran et al. / INTREPID Consortium. **Integrated information and predictive processing theories of consciousness: An adversarial collaborative review**. Neurosci Biobehav Rev 187, 2026. DOI: 10.1016/j.neubiorev.2026.106742.
