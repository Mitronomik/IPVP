# Sandbox-M0 — формальный пререгистрационный контракт Pilot-0

**Статус:** preregistration draft  
**Отношение к теории:** не является новой версией ИПВП и не изменяет v1.5.  
**Назначение:** превратить открытые вопросы v1.5 в exact finite-state тесты, допускающие однозначное уничтожение отдельных конструкций до обучения FF/RNN/GRU.

---

## 1. Главный принцип

До первого вычислительного результата замораживаются:

- физические переменные;
- порядок обновления;
- все transition kernels;
- native policies;
- начальные распределения;
- diagnostic interventions;
- controlled-action probes;
- evaluation ensemble;
- горизонты;
- physical cuts;
- численные tolerances;
- ожидаемые аналитические результаты.

После первого результата ничего из этого не меняется.

Ядро Pilot-0 вычисляется **exact**, без Monte Carlo.

---

# 2. Что именно проверяет Sandbox-M0

Pilot-0 должен отдельно проверить пять вопросов:

1. **State semantics / modelness no-go:** можно ли непротиворечиво совместить полный физический Markov-state с agent-relative predictive representation?
2. **Evaluation measure:** можно ли определить информационные величины без зависимости от произвольной sampling convention?
3. **Causal death:** как \(\mathcal D_K\) ведёт себя при inert и автономных appendages?
4. **Coin invariance:** отделяет ли controlled predictive structure внутреннюю модель от явного RNG?
5. **Recurrence probe:** можно ли определить конечную interventional recurrence measure до перехода к continuous systems?

Ни один тест Pilot-0 не является тестом сознания.

---

# 3. State semantics

В Sandbox-M0 вводятся четыре разных объекта.

## 3.1. Латентное физическое состояние среды

\[
W_t\in\{0,1\}.
\]

\(W_t\) физически существует, но непосредственно контроллером не наблюдается.

---

## 3.2. Сенсорный интерфейс

\[
Y_t\in\{0,1\}.
\]

Это наблюдение, физически доступное контроллеру.

---

## 3.3. Ресурс

\[
R_t\in\{1,2\}.
\]

Исчерпание ресурса переводит систему в специальное absorbing state

\[
\dagger.
\]

---

## 3.4. Внутреннее состояние

\[
Z_t
\]

зависит от типа контроллера.

---

## 3.5. Полный физический Markov-state

Для живой системы:

\[
\boxed{
S_t=(Z_t,W_t,Y_t,R_t).
}
\]

Полное внешнее физическое состояние:

\[
E_t=(W_t,Y_t,R_t).
\]

Физически доступный агенту интерфейс:

\[
\boxed{
B_t^{acc}=(Y_t,R_t).
}
\]

### Важное ограничение

В Pilot-0 **не отождествляются**

\[
E_t,
\qquad
B_t^{acc},
\qquad
B_t\text{ из v1.5}.
\]

Как именно новый state semantics должен отображаться на \(B\) канонического

\[
X=(Z,B)
\]

из v1.5, остаётся **OPEN GATE S**.

Код не имеет права решать этот вопрос автоматически.

---

# 4. State-semantics no-go, который должен проверить Pilot-0

Существуют два очевидных варианта.

### Omniscient representation

Положить:

\[
B_t^{phys}=E_t=(W_t,Y_t,R_t).
\]

Тогда

\[
(Z_t,B_t^{phys})
\]

является Markov-state.

Но внутренний belief о \(W_t\) не может содержать дополнительную one-step predictive information сверх известного \(W_t\).

Для обычной среды:

\[
B_{t+1}^{phys}
\perp
Z_t
\mid
B_t^{phys},A_t,
\]

следовательно:

\[
I(Z_t;B_{t+1}^{phys}\mid B_t^{phys},A_t)=0.
\]

### Interface-relative representation

Положить:

\[
B_t=B_t^{acc}=(Y_t,R_t).
\]

Тогда история и внутренний belief действительно могут содержать predictive information сверх \(B_t^{acc}\).

Но:

\[
(Z_t,B_t^{acc})
\]

в общем случае **не является Markov-state**, поскольку скрытый \(W_t\) влияет на будущее.

### Gate S

Если эти два требования нельзя совместить без дополнительного математического объекта, текущий кандидат

\[
P_H^{model}
\]

из v1.5 считается **не прошедшим Pilot-0**.

В Pilot-0 запрещено чинить его новым scalar post hoc.

---

# 5. Среда Sandbox-M0

## 5.1. Динамика скрытого состояния

\[
P(W_{t+1}|W_t)
=
Q_W
=
\begin{pmatrix}
3/4&1/4\\
1/4&3/4
\end{pmatrix}.
\]

---

## 5.2. Observation channel

\[
P(Y_t|W_t)
=
Q_Y
=
\begin{pmatrix}
3/4&1/4\\
1/4&3/4
\end{pmatrix},
\]

где строки соответствуют \(W=0,1\), столбцы — \(Y=0,1\).

Таким образом:

\[
P(Y_t=W_t)=3/4.
\]

Текущий \(Y_t\) не является sufficient statistic для \(W_t\); история observations содержит дополнительную информацию.

---

# 6. Action space

\[
A_t\in\{0,1\}.
\]

Действие считается правильным, если:

\[
A_t=W_t.
\]

---

# 7. Resource dynamics

Перед переходом \(W_t\rightarrow W_{t+1}\) вычисляется:

\[
r^+(R_t,W_t,A_t)
=
\begin{cases}
2,& A_t=W_t,\\
R_t-1,& A_t\ne W_t.
\end{cases}
\]

Если:

\[
r^+=0,
\]

система переходит в

\[
\dagger
\]

с вероятностью \(1\).

Если \(r^+>0\), то:

\[
R_{t+1}=r^+.
\]

---

# 8. Порядок одного физического шага

Для каждого \(t\):

1. существует физическое состояние
   \[
   (Z_t,W_t,Y_t,R_t);
   \]

2. выбирается native action
   \[
   A_t\sim\kappa
   \]
   либо действие задаётся экспериментальным `do`;

3. обновляется ресурс \(r^+\);

4. если \(r^+=0\), выполняется переход в \(\dagger\);

5. иначе:
   \[
   W_{t+1}\sim Q_W(\cdot|W_t);
   \]

6. затем:
   \[
   Y_{t+1}\sim Q_Y(\cdot|W_{t+1});
   \]

7. обновляется \(Z_{t+1}\) согласно механизму контроллера.

Этот порядок фиксирован.

---

# 9. Перечень внешних состояний

Используется порядок:

\[
\begin{aligned}
e_0&=(0,0,1),\\
e_1&=(0,0,2),\\
e_2&=(0,1,1),\\
e_3&=(0,1,2),\\
e_4&=(1,0,1),\\
e_5&=(1,0,2),\\
e_6&=(1,1,1),\\
e_7&=(1,1,2),\\
e_8&=\dagger.
\end{aligned}
\]

В тройках указан порядок:

\[
(W,Y,R).
\]

---

# 10. Exact controlled transition matrix для \(A=0\)

В указанном выше порядке:

\[
\boxed{
P_0=
\begin{pmatrix}
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&0&0&0&0&0&0&0&1\\
3/16&0&1/16&0&3/16&0&9/16&0&0\\
0&0&0&0&0&0&0&0&1\\
3/16&0&1/16&0&3/16&0&9/16&0&0\\
0&0&0&0&0&0&0&0&1
\end{pmatrix}.
}
\]

---

# 11. Exact controlled transition matrix для \(A=1\)

\[
\boxed{
P_1=
\begin{pmatrix}
0&0&0&0&0&0&0&0&1\\
9/16&0&3/16&0&1/16&0&3/16&0&0\\
0&0&0&0&0&0&0&0&1\\
9/16&0&3/16&0&1/16&0&3/16&0&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&0&0&0&0&0&0&0&1
\end{pmatrix}.
}
\]

Каждая строка должна суммироваться точно в \(1\).

---

# 12. Controller R — Reactive

Внутреннее состояние отсутствует:

\[
Z_t=\varnothing.
\]

Native policy:

\[
\boxed{
A_t=Y_t.
}
\]

Closed-loop transition matrix получается построчно:

\[
P_R(e'|e)
=
P_{Y(e)}(e'|e).
\]

Exact:

\[
\boxed{
P_R=
\begin{pmatrix}
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&9/16&0&3/16&0&1/16&0&3/16&0\\
0&0&0&0&0&0&0&0&1\\
9/16&0&3/16&0&1/16&0&3/16&0&0\\
0&0&0&0&0&0&0&0&1\\
3/16&0&1/16&0&3/16&0&9/16&0&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&3/16&0&1/16&0&3/16&0&9/16&0\\
0&0&0&0&0&0&0&0&1
\end{pmatrix}.
}
\]

---

# 13. Controller I — Inert random bit

\[
Z_t\in\{0,1\}.
\]

Internal update:

\[
P(Z_{t+1}=0)=P(Z_{t+1}=1)=1/2
\]

независимо от всех остальных переменных.

Native action:

\[
\boxed{
P(A_t=0)=P(A_t=1)=1/2,
}
\]

независимо от \(Z_t\).

Определим:

\[
\bar P=\frac{P_0+P_1}{2}.
\]

При порядке состояний

\[
(z=0,e_0\dots e_8,\;
z=1,e_0\dots e_8)
\]

полный \(18\times18\) kernel:

\[
\boxed{
K_I=
\begin{pmatrix}
\frac12\bar P&\frac12\bar P\\
\frac12\bar P&\frac12\bar P
\end{pmatrix}.
}
\]

Текущий \(z_t\) не меняет transition row.

---

# 14. Controller C — Explicit Coin

\[
Z_t\in\{0,1\}.
\]

Internal update такой же:

\[
Z_{t+1}\sim Bernoulli(1/2)
\]

независимо.

Но native policy:

\[
\boxed{
A_t=Z_t.
}
\]

Полный kernel:

\[
\boxed{
K_C=
\begin{pmatrix}
\frac12P_0&\frac12P_0\\
\frac12P_1&\frac12P_1
\end{pmatrix}.
}
\]

Здесь transition row зависит от текущего \(z_t\).

---

# 15. Exact Coin Equivalence на внешнем процессе

Начальный coin:

\[
Z_0\sim Bernoulli(1/2)
\]

независимо от \(E_0\).

Поскольку каждый новый \(Z_t\) генерируется независимо после предыдущего action/environment transition:

\[
Z_t\perp E_t.
\]

Следовательно для Explicit Coin:

\[
P(A_t=a|E_t=e)=1/2.
\]

Поэтому:

\[
\boxed{
P_C(E_{t+1}|E_t)
=
\frac12P_0+\frac12P_1
=
P_I(E_{t+1}|E_t).
}
\]

То есть marginal external Markov process систем I и C совпадает **exactly**.

Это обязательный implementation unit-test.

---

# 16. Начальное распределение

Для всех систем:

\[
P(W_0=0)=P(W_0=1)=1/2.
\]

Затем:

\[
Y_0\sim Q_Y(\cdot|W_0).
\]

Ресурс:

\[
R_0=2.
\]

Для Reactive:

\[
Z_0=\varnothing.
\]

Для Inert и Explicit Coin:

\[
Z_0\sim Bernoulli(1/2)
\]

независимо от \(W_0,Y_0\).

Uniform distribution по всем физическим microstates **не используется**.

---

# 17. Две разные смерти

Pilot-0 обязан различать два объекта.

## 17.1. Operational absorbing event

\[
\boxed{
\tau_{\rm abs}
=
\inf\{t:E_t=\dagger\}.
}
\]

Это свойство специально заданного mortality-wrapper.

## 17.2. Теоретическая causal death

\[
\boxed{
\tau_\dagger
=
\inf\{t:S_t\in\mathcal D_K\}.
}
\]

Это рабочая конструкция v1.5.

Они не предполагаются равными.

---

# 18. Почему primary evaluation ensemble нельзя строить через \(\mathcal D_K\)

Если sampling distribution определяется через

\[
\tau_\dagger,
\]

а сам Pilot-0 тестирует корректность \(\mathcal D_K\), кандидатная конструкция начинает определять выборку, на которой затем оцениваются другие кандидаты.

Кроме того, Inert и Explicit Coin могут иметь разные \(\mathcal D_K\), несмотря на одинаковый внешний процесс.

Поэтому primary evaluation ensemble в Pilot-0 определяется через физический wrapper event

\[
\tau_{\rm abs},
\]

а не через causal death.

Это **pilot protocol**, не новая теория жизни.

---

# 19. Primary evaluation ensemble

Фиксируется:

\[
T_{\rm eval}=32.
\]

Используются равные person-time weights:

\[
w_t=1,\qquad t=0,\ldots,31.
\]

Определяется:

\[
\boxed{
q_{\rm eval}(s)
=
\frac{
\sum_{t=0}^{31}
P(S_t=s,\tau_{\rm abs}>t)
}{
\sum_{t=0}^{31}
P(\tau_{\rm abs}>t)
}.
}
\]

Entropy и mutual information считаются в bits:

\[
\log=\log_2.
\]

---

# 20. Secondary evaluation controls

После primary analysis, без изменения параметров, разрешены:

### Causal-death conditioned ensemble

\[
q_{\mathcal D}(s)
\propto
\sum_t
P(S_t=s,\tau_\dagger>t).
\]

### QSD

Только если для конкретной subchain проверены условия существования и определено, какой QSD используется.

QSD не является primary ensemble.

---

# 21. Viability horizons

Native viability вычисляется exact для:

\[
\boxed{
\mathcal T_V=\{1,2,4,8,16,32\}.
}
\]

Определение остаётся каноническим:

\[
V_T^{nat}(s)
=
P_s^\kappa(\tau_\dagger>T).
\]

---

# 22. Exact \(\mathcal D_K\): ожидаемые результаты

Эти результаты выводятся аналитически из зафиксированных kernels и являются обязательными unit-tests реализации.

## Reactive

Текущий action равен \(Y\).

При:

\[
R=1,\qquad Y\ne W
\]

следующее состояние всегда \(\dagger\).

Поэтому:

\[
\boxed{
\mathcal D_K^{R}
=
\{
e_2,e_4,\dagger
\}.
}
\]

---

## Inert

Из любого живого \(R=1\) состояния остаётся вероятность \(1/2\) выбрать правильное действие.

Следовательно живые states не имеют transition row, совпадающего с death class.

При сохранении двух значений внутреннего \(z\) после смерти:

\[
\boxed{
\mathcal D_K^{I}
=
\{
(0,\dagger),(1,\dagger)
\}.
}
\]

---

## Explicit Coin

Если:

\[
R=1,\qquad Z\ne W,
\]

текущий coin уже детерминирует неправильное действие и следующий переход в death-state.

Следовательно:

\[
\boxed{
\mathcal D_K^{C}
=
\{
(z,w,y,1):z\ne w
\}
\cup
\{
(0,\dagger),(1,\dagger)
\}.
}
\]

Значение \(Y\) в первой части множества произвольное.

---

# 23. Важный ожидаемый red-team результат

Несмотря на:

\[
P_C(E_{t+1}|E_t)=P_I(E_{t+1}|E_t),
\]

получаем:

\[
\boxed{
\mathcal D_K^{C}
\ne
\mathcal D_K^{I}.
}
\]

Это **не implementation bug**.

Это прямое следствие того, что в одной реализации источник stochastic action маргинализован, а в другой представлен физическим состоянием.

Pilot-0 должен зафиксировать этот факт.

### Интерпретация

Если будущая теория требует coin invariance также от

\[
\mathcal D_K
\]

и viability, текущая конструкция не проходит pair-test.

Если coin invariance требуется только от modelness / predictive abstraction, это должно быть явно ограничено именно этим уровнем.

Решение нельзя принимать после просмотра следующих benchmark results.

---

# 24. Causal-death appendage suite

Отдельно от mortality wrapper тестируется dead core:

\[
d\rightarrow d.
\]

---

## 24.1. Base dead

Matrix:

\[
K=[1].
\]

Результат:

\[
\boxed{
\mathcal D_K=\{d\}.
}
\]

---

## 24.2. Dead × persistent inert bit

Appendage:

\[
m_{t+1}=m_t.
\]

Matrix:

\[
K=
\begin{pmatrix}
1&0\\
0&1
\end{pmatrix}.
\]

Каждый singleton является causally dead class.

Поэтому:

\[
\boxed{
\mathcal D_K=\{(d,0),(d,1)\}.
}
\]

---

## 24.3. Dead × fresh random bit

\[
m_{t+1}\sim Bernoulli(1/2).
\]

Matrix:

\[
K=
\begin{pmatrix}
1/2&1/2\\
1/2&1/2
\end{pmatrix}.
\]

Обе строки идентичны, множество invariant.

Поэтому:

\[
\boxed{
\mathcal D_K=\{(d,0),(d,1)\}.
}
\]

---

## 24.4. Dead × autonomous clock

\[
m_{t+1}=1-m_t.
\]

Matrix:

\[
K=
\begin{pmatrix}
0&1\\
1&0
\end{pmatrix}.
\]

Строки различны, singleton sets не invariant.

Следовательно:

\[
\boxed{
\mathcal D_K=\varnothing.
}
\]

---

## 24.5. Dead × nontrivial LFSR/cycle

Для deterministic cycle длины \(L>1\):

\[
x_{t+1}=f(x_t)
\]

с одним циклом длины \(L\).

Получаем:

\[
\boxed{
\mathcal D_K=\varnothing.
}
\]

если переходы по состояниям цикла различаются.

---

# 25. Интерпретация appendage test

`dead × oscillator` **не является заранее объявленным провалом** \(\mathcal D_K\).

Тест устанавливает более точный факт:

\[
\mathcal D_K
\]

определяет прекращение причинной динамики **всего выбранного state scope**.

Автономный clock продолжает причинный процесс.

Следовательно вопрос:

> является ли clock частью кандидата?

возвращает нас к physical factorization / subject boundary.

Если результат считается нежелательным, исправлять надо не численный threshold, а scope/anchor semantics.

---

# 26. Diagnostic interventions для \(C^\star\)

Для Sandbox-M0 фиксируется общий внешний набор:

\[
\boxed{
\Xi_{\rm diag}
=
\{
do(Y_t=0),
do(Y_t=1),
do(R_t=1),
do(R_t=2)
\}.
}
\]

Интервенция выполняется непосредственно перед native action selection.

После одного шага система возвращается к native dynamics.

### Ограничение

Набор не меняется между Reactive, Inert и Explicit Coin.

В Pilot-0 никакие внутренние \(Z\)-specific perturbations не добавляются после просмотра результатов.

---

# 27. Ожидаемое поведение \(C^\star\)

До разрешения Gate S точный размер \(C^\star\) **не является preregistered scientific target**.

Но несколько структурных свойств обязательны.

### Inert

Текущий \(z_t\) не влияет:

- на native transition law;
- на common external diagnostic interventions.

Поэтому состояния, различающиеся только по \(z\), должны быть bisimulation-equivalent:

\[
\boxed{
(z=0,e)\sim(z=1,e)
}
\]

при прочих равных causal signatures.

### Explicit Coin

Текущий \(z_t\) меняет native action, а значит и transition kernel.

Поэтому в общем случае:

\[
\boxed{
(z=0,e)\not\sim(z=1,e).
}
\]

### Следствие

Не требуется:

\[
C^\star_{\rm coin}=C^\star_{\rm inert}.
\]

Не требуется:

\[
H(C^\star|B)_{\rm coin}
=
H(C^\star|B)_{\rm inert}.
\]

Это было бы противоречием самому native-bisimulation definition.

---

# 28. Controlled predictive probe

Native future **не используется** для проверки action mediation.

Вводится отдельный диагностический action-clamp protocol.

Он не принадлежит:

\[
\Pi_{\rm pot}.
\]

Он не используется для native viability.

Он не используется при построении \(C^\star\).

---

# 29. Probe-action codebooks

Горизонты:

\[
\boxed{
\mathcal H=\{1,2,4\}.
}
\]

Для каждого \(H\):

\[
\boxed{
\mathcal U_H=\{0,1\}^H.
}
\]

То есть используются **все** бинарные open-loop action sequences данного горизонта.

Probe variable:

\[
U\sim Uniform(\mathcal U_H)
\]

и

\[
U\perp S_t.
\]

Затем:

\[
\boxed{
do(A_{t:t+H-1}=U).
}
\]

После горизонта система возвращается к native policy.

---

# 30. Controlled future

Определяется:

\[
F_H
=
B_{t+1:t+H}^{acc}.
\]

Если система достигает absorbing state до окончания горизонта, последующие элементы \(F_H\) принимают специальное значение:

\[
\dagger.
\]

Таким образом \(F_H\) определён для любой trajectory.

---

# 31. Primary predictive object Pilot-0

До решения Gate S **не вводится новый fundamental modelness scalar**.

Первичным диагностическим объектом является controlled predictive morph внутреннего состояния:

\[
\boxed{
\mathcal M_H^Z(z,b,u)
=
P(
F_H
\mid
Z_t=z,
B_t^{acc}=b,
do(A_{t:t+H-1}=u)
).
}
\]

Распределение скрытого \(W_t\) при фиксированных \((z,b)\) определяется primary evaluation ensemble \(q_{\rm eval}\).

---

# 32. Диагностическая MI-проекция

Разрешается вычислять:

\[
\boxed{
J_H^Z
=
I(
Z_t;
F_H
\mid
B_t^{acc},U
).
}
\]

Но:

\[
J_H^Z
\]

**не называется новой координатой сознания или modelness measure**.

Это unit-test controlled predictive relevance.

---

# 33. Expected controlled-prediction results

## Reactive

\(Z\) отсутствует.

По определению:

\[
\boxed{
J_H^Z=0.
}
\]

---

## Inert

\(Z_t\) независим от среды и не используется после action clamp.

Следовательно:

\[
\boxed{
\mathcal M_H^Z(0,b,u)
=
\mathcal M_H^Z(1,b,u)
}
\]

для всех допустимых \(b,u,H\).

И:

\[
\boxed{
J_H^Z=0.
}
\]

---

## Explicit Coin

При `do(A sequence)` путь

\[
Z_t\rightarrow A_t\rightarrow E_{t+1}
\]

разрывается.

При зафиксированном generative timing \(Z_t\) также независим от текущего \(E_t\).

Поэтому:

\[
\boxed{
\mathcal M_{H,C}^Z
=
\mathcal M_{H,I}^Z
}
\]

и:

\[
\boxed{
J_{H,C}^Z
=
J_{H,I}^Z
=
0.
}
\]

Это основной exact coin/action-mediation unit-test.

---

# 34. Что Pilot-0 НЕ требует от Coin Test

Не требуется:

\[
|C^\star_C|=|C^\star_I|.
\]

Не требуется:

\[
\mathcal D_K^C=\mathcal D_K^I.
\]

Не требуется:

\[
H(C^\star|B)_C
=
H(C^\star|B)_I.
\]

Требуется exact equality **controlled predictive structure**, когда внешний stochastic process и action clamp совпадают.

Если проект хочет более сильную equivalence, она должна быть сформулирована отдельно как новая теоретическая гипотеза.

---

# 35. Почему текущий \(P_H^{model}\) не используется как repaired formula

Не принимается замена вида:

\[
I(
C_t^\star;
F_H
\mid
B_t,
A_{t:t+H-1}
).
\]

Статистическое conditioning на переменной, являющейся функцией \(C_t^\star\) и другого шума, может открыть collider dependence.

Для causal блокировки action mediation используется только:

\[
do(A_{t:t+H-1}=u).
\]

---

# 36. DIB Gate

Conditional-DIB **не вычисляется как scientific result**, пока не решён Gate S:

> какой объект является корректным носителем internal predictive representation?

Если Gate S разрешён, future variable для DIB фиксируется тем же controlled experiment:

\[
F_H=B_{t+1:t+H}^{acc,do(U)}.
\]

Предлагаемый conditional relevance:

\[
I(Y;F_H\mid B_t^{acc},U).
\]

Но до разрешения semantic gate это лишь preregistered continuation, а не изменение v1.5.

---

# 37. Separate recurrence module R0

Recurrence branch не использует:

- \(C^\star\);
- DIB partitions;
- predictive morph.

Для проверки implementation вводятся две exact binary networks.

---

# 38. Feed-forward recurrence control

Физические компоненты:

\[
X_t,Y_t\in\{0,1\}.
\]

Dynamics:

\[
X_{t+1}=X_t,
\]

\[
Y_{t+1}=X_t.
\]

При intervention:

\[
do(X_t=U),
\qquad U\in\{0,1\},
\]

получаем:

\[
C^{probe}_{X\to Y}(1)=1\text{ bit}.
\]

При intervention на \(Y\):

\[
C^{probe}_{Y\to X}(1)=0.
\]

Следовательно:

\[
\boxed{
E^{probe}_{X|Y}(1)=0.
}
\]

---

# 39. Reciprocal recurrence control

Dynamics:

\[
X_{t+1}=Y_t,
\]

\[
Y_{t+1}=X_t.
\]

Тогда:

\[
C^{probe}_{X\to Y}(1)=1,
\]

\[
C^{probe}_{Y\to X}(1)=1.
\]

Следовательно:

\[
\boxed{
E^{probe}_{X|Y}(1)=1\text{ bit}.
}
\]

Это implementation positive control рекуррентности, а не сознания.

---

# 40. Определение finite probe capacity

Для стороны \(A\) физического cut:

\[
\pi=A|B
\]

задаётся конечный codebook:

\[
U\in\mathcal U_A.
\]

Определяется:

\[
\boxed{
C_{A\rightarrow B}^{probe}(T)
=
\max_{p(u)}
\frac1T
I(
U;
B_{1:T}^{do(U)}
).
}
\]

И:

\[
\boxed{
E_\pi^{probe}(T)
=
\min
\left(
C_{A\rightarrow B}^{probe}(T),
C_{B\rightarrow A}^{probe}(T)
\right).
}
\]

Это **не объявляется равным**

\[
E_\pi^{cap}
\]

из v1.5.

Это finite operational surrogate для проверки well-posedness и estimator pipeline.

---

# 41. Численный метод для probe capacity

Для finite channel \(U\rightarrow B_{1:T}\):

- channel probabilities вычисляются exact;
- channel capacity может вычисляться Blahut–Arimoto;
- convergence tolerance:
  \[
  10^{-10}\text{ bit};
  \]
- на analytically soluble binary controls результат должен совпасть с exact value с ошибкой:
  \[
  <10^{-10}.
  \]

---

# 42. Physical-factorization test для recurrence

До continuous networks фиксируются две заранее выбранные декомпозиции одной deterministic four-bit ring:

\[
x_1'=x_4,\qquad
x_2'=x_1,\qquad
x_3'=x_2,\qquad
x_4'=x_3.
\]

Проверяются cuts:

\[
\boxed{
\pi_1=
\{x_1\}
\mid
\{x_2,x_3,x_4\},
}
\]

\[
\boxed{
\pi_2=
\{x_1,x_2\}
\mid
\{x_3,x_4\}.
}
\]

Underlying micro-intervention alphabet одинаков:

- overwrite одного выбранного physical bit в \(0\);
- overwrite в \(1\);
- baseline.

Нельзя давать coarse factorization более мощный perturbation budget, чем micro factorization.

Four-bit ring является исключительно estimator/factorization control.

Высокое значение recurrence у него **не считается свидетельством сознания**.

---

# 43. Boundary posterior

В Pilot-0:

\[
\boxed{
P(\pi|\mathcal D)
\text{ не вычисляется}.
}
\]

Причина: не определены prior и likelihood.

Используется только заранее объявленное finite cut ensemble:

\[
\Pi_{\rm pre}.
\]

Публикуется полный профиль:

\[
\boxed{
\{E_\pi^{probe}\}_{\pi\in\Pi_{\rm pre}}.
}
\]

Никакой posterior terminology в результатах Pilot-0 не используется.

---

# 44. Exact versus numerical comparisons

## Exact objects

Следующие результаты сравниваются символически:

- transition matrices;
- row sums;
- \(\mathcal D_K\);
- external coin/inert kernel;
- partitions при exact bisimulation;
- controlled predictive distributions на rational sandbox.

Для них tolerance концептуально равен:

\[
0.
\]

---

## Floating implementation tolerance

Для sanity-check floating implementation:

\[
\boxed{
\epsilon_{\rm float}=10^{-12}.
}
\]

---

## Capacity solver

\[
\boxed{
\epsilon_{\rm cap}=10^{-10}\text{ bit}.
}
\]

---

# 45. Seed

Основные результаты Pilot-0 не используют RNG simulation.

Если запускается необязательная Monte Carlo sanity replication:

\[
\boxed{
seed=20260827.
}
\]

Она не используется для принятия scientific conclusions.

---

# 46. Gate table

| Gate | Требование | Результат, разрешающий движение дальше |
|---|---|---|
| K | Exact kernels | Все строки stochastic, matrices совпадают с preregistration |
| D | Causal death | Алгоритм воспроизводит аналитические \(\mathcal D_K\) для всех controls |
| C | Coin external equivalence | External kernel Inert = Explicit Coin exact |
| P | Controlled prediction | Inert = Coin; \(J_H^Z=0\) |
| S | State semantics | Найден непротиворечивый predictive-state object либо текущая modelness branch формально отвергнута |
| R | Recurrence probe | FF даёт \(E=0\), reciprocal system \(E=1\) |
| F | Factorization | Один intervention budget корректно переносится между двумя cuts |

---

# 47. Правила остановки

Pilot-0 останавливает соответствующую ветку, если:

### Modelness branch

Невозможно одновременно обеспечить:

- physical Markov semantics;
- agent-relative predictive meaning;
- отсутствие внешнего latent-state leakage;
- action-mediation invariance.

Тогда текущая modelness construction v1.5 отвергается.

---

### Coin branch

Если при exact external equivalence и action `do`:

\[
\mathcal M_{H,C}^Z
\ne
\mathcal M_{H,I}^Z,
\]

ошибка находится либо в экспериментальном контракте, либо в самой candidate construction.

Новые coordinates не добавляются.

---

### Causal-death branch

Если математический алгоритм не воспроизводит preregistered appendage results, implementation неверен.

Если результаты воспроизводятся, но философски/физически неприемлемы, проблема локализуется в:

\[
\mathcal D_K
\quad\text{или}\quad
\text{candidate scope}.
\]

Threshold менять запрещено.

---

### Recurrence branch

Если finite \(E^{probe}\) не различает exact feed-forward и reciprocal controls, recurrence construction не допускается к neural benchmark.

---

# 48. Что должно быть опубликовано после Pilot-0

Без выбора «красивых» результатов публикуются:

1. все exact kernels;
2. state ordering;
3. \(\mathcal D_K\) каждого control;
4. \(V_T^{nat}\) по всему state space;
5. external coin/inert equivalence;
6. controlled predictive morphs;
7. все \(J_H^Z\);
8. exact/finite recurrence channels;
9. \(E_\pi^{probe}\) для всех preregistered cuts;
10. список passed/failed gates;
11. список конструкций, которые должны быть отвергнуты.

---

# 49. Что запрещено после Pilot-0

Нельзя:

- менять \(Q_W\);
- менять observation noise;
- менять mortality dynamics;
- менять \(T_{\rm eval}\);
- менять initial distribution;
- заменять `do` на conditioning;
- добавлять новый modelness scalar;
- менять \(\Xi_{\rm diag}\);
- выбирать другой cut потому, что текущий неудобен;
- заменять \(\mathcal D_K\) после appendage result;
- вводить boundary posterior без generative model;
- начинать GRU до закрытия Gate S и Gate R.

---

# 50. Критерий допуска к Pilot-1

Переход:

\[
\text{Pilot-0}
\rightarrow
\text{Pilot-1}
\]

разрешён только если:

1. finite kernels воспроизводятся exact;
2. causal-death algorithm прошёл все algebraic controls;
3. coin/inert external equivalence подтверждена;
4. controlled prediction убивает action-RNG relevance;
5. state-semantics fork получил формальное решение **или modelness branch честно отвергнута и сформулирована новая конструкция, которая снова проходит путь с начала**;
6. finite recurrence probe различает one-way и reciprocal causation;
7. intervention budget и cut semantics заморожены.

Только после этого допускаются:

\[
\text{finite predictive controller}
\rightarrow
\text{FF+delay}
\rightarrow
\text{random RNN}
\rightarrow
\text{trained GRU}.
\]

---

# 51. Главный ожидаемый научный результат Pilot-0

Pilot-0 не обязан сохранить v1.5.

Наиболее содержательными допустимыми результатами являются:

\[
\boxed{
\text{modelness candidate rejected},
}
\]

\[
\boxed{
\mathcal D_K
\text{ оказывается scope-dependent},
}
\]

\[
\boxed{
E_{\rm int}^{cap}
\text{ требует ограниченного intervention class},
}
\]

или

\[
\boxed{
\text{текущая архитектура переживает все finite controls}.
}
\]

Любой из этих исходов является прогрессом, если причина установлена до neural benchmark.