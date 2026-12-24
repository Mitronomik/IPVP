# Pilot-0 — Amendment RFH1

**Статус:** additive preregistration amendment к `Sandbox-M0 — формальный пререгистрационный контракт Pilot-0`.

**Назначение:** закрыть недоопределённость Gate F, зафиксировать exact Gate R и заранее определить adversarial control `inert history tape` до локального confirmatory запуска.

**Не изменяет:** v1.5, Sandbox-M0, результаты K/D/C/P/S.

После локального commit этого amendment параметры ниже не меняются до запуска R/F/history-control.

---

## 1. Gate R — exact recurrence controls

Используется только горизонт

\[
T=1.
\]

### R-FF

Две физические компоненты:

\[
X_t,Y_t\in\{0,1\}.
\]

Динамика:

\[
X_{t+1}=X_t,\qquad Y_{t+1}=X_t.
\]

Для направления `X→Y` probe input:

\[
U\in\{0,1\},\qquad do(X_t=U).
\]

Для `Y→X`:

\[
do(Y_t=U).
\]

Ожидается exact:

\[
C^{probe}_{X\to Y}(1)=1,\qquad C^{probe}_{Y\to X}(1)=0,
\]

\[
\boxed{E^{probe}_{X|Y}(1)=0.}
\]

### R-RECIPROCAL

\[
X_{t+1}=Y_t,\qquad Y_{t+1}=X_t.
\]

Ожидается exact:

\[
C^{probe}_{X\to Y}(1)=1,
\qquad
C^{probe}_{Y\to X}(1)=1,
\]

\[
\boxed{E^{probe}_{X|Y}(1)=1\ \text{bit}.}
\]

Для этих двух deterministic binary channels capacity вычисляется аналитически, без numerical optimizer.

---

## 2. Gate F — недостающий evaluation contract

Sandbox-M0 фиксирует four-bit ring и два cuts, но не задаёт ensemble исходных microstates. Без него канал

\[
P(B_{1:T}^{do(U)}\mid U)
\]

не определён.

Для **этого estimator/factorization control בלבד** фиксируется:

\[
X_0\sim Uniform(\{0,1\}^4).
\]

Это protocol choice для Gate F и не объявляется фундаментальной физической мерой.

Динамика ring:

\[
x_1'=x_4,\quad x_2'=x_1,\quad x_3'=x_2,\quad x_4'=x_3.
\]

Cuts:

\[
\pi_1=\{x_1\}\mid\{x_2,x_3,x_4\},
\]

\[
\pi_2=\{x_1,x_2\}\mid\{x_3,x_4\}.
\]

Horizons:

\[
\boxed{T\in\{1,2,4\}.}
\]

### Probe semantics

Каждый probe является **однократным вмешательством в момент 0**, затем ring эволюционирует без дальнейших вмешательств.

Для source-side \(A\) codebook:

\[
\mathcal U_A=
\{baseline\}
\cup
\{do(x_i=0),do(x_i=1):i\in A\}.
\]

Каждый non-baseline codeword изменяет **не более одного физического micro-bit**.

Coarse cut не получает multi-bit overwrite и не получает больший per-codeword intervention budget.

Output — полная trajectory target-side:

\[
B_{1:T}.
\]

Finite probe capacity:

\[
C^{probe}_{A\to B}(T)
=
\frac1T\max_{p(u)}I(U;B_{1:T}^{do(U)}).
\]

Numerical capacity solver tolerance:

\[
10^{-10}\ \text{bit}.
\]

### Gate F pass criterion

Gate F проверяет **не factorization invariance значения**, а корректность protocol transfer:

1. uniform 16-state ensemble exact;
2. каждый channel row stochastic exact;
3. каждый non-baseline probe меняет максимум один micro-bit;
4. тот же micro-intervention semantics используется во всех cuts и направлениях;
5. capacity solver converges с upper-lower gap \(<10^{-10}\) bit;
6. публикуется полный профиль для обоих cuts и всех горизонтов без post-hoc threshold.

Любая обнаруженная разница между cuts публикуется как diagnostic result; она не превращается post hoc в новый scalar.

---

## 3. Adversarial control H — inert history tape

Этот control проверяет separation:

\[
\text{predictive representation}
\neq
\text{internal reciprocal recurrence}.
\]

Используется тот же binary latent/observation process, что в confirmatory Gate S1:

\[
P(W_{t+1}=W_t)=3/4,
\qquad
P(Y_t=W_t)=3/4.
\]

Внутренние физические компоненты:

\[
C_t=Y_t,
\qquad
T_t=Y_{t-1}.
\]

`C` — текущий observation register, `T` — inert history tape.

Update:

\[
T_{t+1}=C_t,
\]

а

\[
C_{t+1}=Y_{t+1}
\]

задаётся внешним sensory process и не читает \(T_t\).

### Predictive preregistration

В момент, соответствующий S1,

\[
I(T_1;Y_2\mid C_1)
=
I(Y_0;Y_2\mid Y_1)
>0.
\]

Численное значение должно совпасть с confirmatory S1:

\[
\boxed{J_{tape}=0.001634755365\ldots\ \text{bit}.}
\]

### Recurrence preregistration

При

\[
do(C_t=U),\quad U\in\{0,1\},
\]

\[
T_{t+1}=U,
\]

поэтому

\[
C^{probe}_{C\to T}(1)=1\ \text{bit}.
\]

При

\[
do(T_t=U)
\]

распределение \(C_{t+1}=Y_{t+1}\) не зависит от \(U\), поэтому

\[
C^{probe}_{T\to C}(1)=0.
\]

Следовательно:

\[
\boxed{E^{probe}_{C|T}(1)=0.}
\]

### Adversarial pass criterion

Control проходит separation test только если одновременно:

\[
J_{tape}>0
\]

и

\[
E^{probe}_{C|T}(1)=0.
\]

Это **не доказывает** достаточность recurrence для сознания. Оно только показывает, что predictive history сама по себе не обязана получать reciprocal-internal score.

---

## 4. Запреты

После локального commit amendment запрещено до запуска:

- менять uniform initialization four-bit ring;
- менять горизонты \(1,2,4\);
- добавлять multi-bit probe;
- убирать baseline из Gate F codebook;
- менять normalization \(1/T\);
- менять inert-history dynamics;
- вводить threshold factorization robustness по увиденным значениям.
