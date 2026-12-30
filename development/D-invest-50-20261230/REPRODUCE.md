# D-invest-50 · Воспроизведение

Работать из каталога этого эксперимента. Расчёт проведён на CPU, Python 3.12.16, NumPy 2.3.5, Matplotlib 3.10.8 для рисунка. Исключить многопоточность при запуске Python. Побайтовое равенство на другой версии BLAS, процессора или библиотеки сжатия не предполагается. Не запускать Python с -O. Код унаследованных модулей используется через импорт.

## Проверка сохранённого пакета

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 tools/verify.py
for i in D49 LOCK TRAIN TEST; do sha256sum -c "$i.sha256"; done
bash recheck.sh
python3 -Werror audit_train.py
python3 -Werror audit.py
```

recheck.sh создаёт временную копию, пересобирает индексы и таблицы, сверяет байты с оригиналами и удаляет временную копию. Два Python-аудита отдельно воспроизводят арифметику обучения и тестовых решений, используя общие входы. Файлы audit-first.py и audit-second.py сохранены как история ошибок проверяющего кода. Их не запускать для приёмки.

## Полный расчёт в свежем каталоге

Команды для Bash. Каталог повторного расчёта останется в tmp. Писать поверх исходных данных не требуется.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base="$PWD"
dst="$(mktemp -d)"
echo "$dst"
mkdir "$dst"/{raw,tools,results}
cp *.py *.sha256 PROTOCOL.md "$dst/"
cp tools/verify.py "$dst/tools/"
cp raw/{weights,readers,fit*,train,order,mix*}.npz "$dst/raw/"
cd "$dst"
sha256sum -c LOCK.sha256
python3 -Werror checks.py
python3 -Werror train50.py
sha256sum -c TRAIN.sha256
python3 -Werror trials.py
python3 -Werror score50.py
python3 -Werror summarize.py
python3 -Werror audit_train.py
python3 -Werror audit.py
python3 example.py > results/example.json
python3 plot.py
for f in raw/*.npz results/*.csv results/*.json; do cmp "$base/$f" "$f"; done
```

## Структура данных

Все NPZ читаются с allow_pickle=False. Ключи и формы доступны через numpy.load. Разметка осей в порядке записи.

* D49.sha256 перечисляет привезённые из D49 модули, обучающие ленты и параметры. LOCK.sha256 фиксирует также план и обучение M. TRAIN.sha256 фиксирует файлы обученных M, TEST.sha256 фиксирует испытания, подсчёт и проверку обучения.
* raw/mask*.npz содержит code[384,12,128]. Биты от младшего к старшему кодируют операции O и H (0 для F, 1 для I), выбор H и положительную выплату. path содержит 321 параметр на старте и через каждые восемь обновлений. digest хранит SHA256 вектора после каждого обновления. m и v содержат конечные моменты Adam. Пять столбцов stats приведены по блокам в results/training.csv.
* raw/held{0,3,6,9}.npz содержит по три последовательных блока с номерами от 6001 плюс смещение. Каждый включает 256 эпизодов. shift меняет порядок показа.
* raw/templates*.npz содержит op[шаблон,4+K], указатели p[шаблон,5+K], word[16,4] с битами положительных выплат, delta[шаблон,16] с разностью успехов F и I, fold с номером порядка первых действий. После первого слова идут только положительные выплаты. Восстановление h выполняет trials.states.
* raw/pair*.npz содержит coef[6,13], score[шаблон,16], o и l (выходы O и H в координатах операций), inputs[шаблон,16,6] с четырьмя наблюдениями и двумя рекомендациями в исходном кодировании переключателя. Массивы live и fixed имеют оси [X/Z/M/U, порядок, шаблон, слово]. Они дают выбранную операцию при реальных и при подставленных советах. Суффикс _pf обозначает вероятность F у X при тех же порядках. В raw/index*.npz лежат template, left и right всех кандидатов. Условие включения — same & conflict.
* raw/free*.npz содержит game[блок,шаг,политика,мир,256] с теми же четырьмя битами, что в code. Политики идут O,H,X,Z,M,U,W,P. Миры идут F,I,noise,FI,IF. В shadow[блок,решение 7/11,порядок,мир F/I,256] записаны операции X без продвижения игры. Ключ группы в groups.csv равен 32 × указатель + 16 × прошлый указатель + 8 × прошлый адрес + 4 × прошлый успех + 2 × O + H. Все слагаемые используют биты. Пустое поле доли означает отсутствие знаменателя.
* В results/pairs.csv right0 и right1 относятся к двум порядкам. correct требует обоих порядков в одной паре. change учитывает хотя бы один изменённый ответ. Критерии рассчитаны по отдельным сетям в results/criteria.csv. Для рисунка, примера и описательных объединений новых условий успеха нет.

## История фиксации

| Стадия | Commit |
|---|---|
| База D49 | 9ccbe393140c7b26c63da5e1a02341d2a9e0b6bc |
| План и исходные операнды | dba8857dff19dddfb53c1e7592fb2d7201414d74 |
| Код обучения M | de19ebc62399e6e9bb5cac9b608220511327bc5f |
| Обученные M и маршруты проверки | 5596f4371ff284af1a58f02dbd37e8aa072eb1cd |
| Подсчёт и сверка до испытаний | ee4b7ad65e40390194cc08466dd400a8e0fd41f0 |
| Результаты до итоговой перекрёстной проверки | 73a7511e6df4b4384f02a893cc8a72858d78c637 |
