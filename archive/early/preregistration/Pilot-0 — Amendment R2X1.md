# Pilot-0 — Amendment R2X1

**Статус:** additive preregistration amendment.  
**Base:** `pilot0-rfh-v1`.  
**Назначение:** обязательный exact red-team блок `identity / reset / shift / LFSR` до finite predictive controller и до FF/RNN/GRU.

Этот amendment не изменяет v1.5, Sandbox-M0, Gate S или RFH1. Он добавляет заранее фиксированные отрицательные/ортогональные controls для уже разделённых ветвей predictive representation и internal recurrence.

## 1. Никакой новой координаты

В R2X1 не вводится новый scalar. Используются только уже зафиксированные диагностические объекты:

- controlled/agent-relative predictive relevance, диагностически отображаемая через conditional MI `J` и exact conditional-independence test;
- finite reciprocal recurrence probe `E_probe`.

## 2. Общая predictive environment

Для проверки predictive relevance используется confirmatory S1 environment из Gate S без resource/death/action shortcut:

\[
Q_W=Q_Y=
\begin{pmatrix}
3/4&1/4\\
1/4&3/4
\end{pmatrix}.
\]

В автономных identity/reset/LFSR controls внутреннее состояние и S1 environment инициализируются независимо. Поэтому preregistered prediction:

\[
I(Z_t;Y_{t+1}\mid Y_t)=0
\]

и это должно подтверждаться exact conditional independence, а не только floating MI.

## 3. Identity control

Внутреннее состояние `(X,Y)∈{0,1}²`, uniform over 4 states:

\[
X'=X,\qquad Y'=Y.
\]

Cut: `X | Y`. Single-microbit intervention codebook совпадает по бюджету с RFH1.

Ожидание:

\[
J_{identity}=0,\qquad E_{identity}^{probe}(1)=0.
\]

Self-persistence не считается reciprocal cross-cut recurrence.

## 4. Reset control

\[
X'=0,\qquad Y'=0.
\]

Ожидание:

\[
J_{reset}=0,\qquad E_{reset}^{probe}(1)=0.
\]

## 5. Passive history shift register

Используется length-2 inert history tape. В evaluation time `t=2`:

\[
H_2=(Y_1,Y_0),\qquad B_2^{acc}=Y_2,\qquad F=Y_3.
\]

Внутренняя shift-динамика:

\[
H_1'=Y_t,\qquad H_2'=H_1.
\]

Пререгистрированный exact predictive witness при `Y₂=0`:

\[
P(Y_3=1\mid H_2=(0,0),Y_2=0)=\frac{23}{56},
\]

\[
P(Y_3=1\mid H_2=(1,1),Y_2=0)=\frac{19}{40}.
\]

Следовательно conditional independence должна быть exact false и `J_shift>0`.

Recurrence cut: `H1 | H2`.

\[
C_{H1\to H2}^{probe}(1)=1,
\qquad
C_{H2\to H1}^{probe}(1)=0,
\]

поэтому:

\[
\boxed{E_{shift}^{probe}(1)=0.}
\]

Это обязательный predictive-but-not-reciprocal control.

## 6. Autonomous 4-bit LFSR

Физическое состояние:

\[
Z=(x_1,x_2,x_3,x_4)\in\{0,1\}^4,
\]

uniform over all 16 microstates для recurrence probe и независимо от S1 environment для predictive test.

Динамика фиксируется:

\[
(x_1',x_2',x_3',x_4')
=
(x_2,x_3,x_4,x_1\oplus x_4).
\]

Expected cycle structure:

- `0000` — fixed point;
- все 15 nonzero states — один period-15 cycle.

Predictive expectation относительно независимой S1 environment:

\[
\boxed{J_{LFSR}=I(Z_t;Y_{t+1}\mid Y_t)=0}
\]

с exact conditional independence.

Recurrence cut:

\[
\pi_1=\{x_1\}\mid\{x_2,x_3,x_4\}.
\]

Используется тот же single-microbit intervention budget, что RFH1. На `T=1` preregistered exact result:

\[
C_{A\to B}^{probe}=1\text{ bit},
\qquad
C_{B\to A}^{probe}=1\text{ bit},
\]

\[
\boxed{E_{LFSR}^{probe}(1)=1\text{ bit}.}
\]

Для `A→B` `baseline` должен быть exact 1/2-mixture двух rows `do(x1=0/1)`, а их supports должны быть disjoint. Для `B→A`, `do(x2=0/1)` даёт disjoint binary outputs. Эти свойства являются частью exact test.

LFSR с высокой recurrence не является positive consciousness control. Напротив, он должен демонстрировать, что recurrence сама по себе недостаточна.

## 7. Пререгистрированная quadrant table

| Control | external predictive relevance | reciprocal recurrence |
|---|---:|---:|
| reset | 0 | 0 |
| identity | 0 | 0 |
| passive history shift | >0 | 0 |
| autonomous LFSR | 0 | >0 (`E=1` at T=1) |

R2X1 = PASS только если вся таблица воспроизводится без изменения kernels, ensembles, cuts или intervention budgets.

## 8. Stop rule

Если passive shift получает reciprocal `E>0`, separation history-vs-recurrence не прошла control.

Если autonomous LFSR получает nonzero external predictive relevance к независимой S1 environment, predictive protocol/implementation некорректен.

Если identity/reset получают cross-cut recurrence, recurrence probe некорректно интерпретирует self-persistence/reset как integration.

Никакая новая координата после такого FAIL не добавляется.
