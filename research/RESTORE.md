# Как проверить и открыть материалы

[Навигация](README.md) · [Реестр архивов](archives.csv) · [Состав части в Git](included.csv) · [Контрольные суммы больших архивов](releases.sha256)

## Быстрая проверка

Работайте из корня репозитория. Нужен Python 3.11 или новее. Первая команда проверяет ранее опубликованные серии, вторая проверяет дополнение от 24 декабря, включая файлы GRU и порядок сборки частей.

```sh
python3 tools/verify.py
python3 research/verify.py
```

Для воспроизведения чисел рукописи из сохранённых данных нужен NumPy 2.1.3. Выполните в новой папке с копией репозитория. Приложение использует эталонные цели в дополнительном анализе. Скрипты не обучают сети.

```sh
mkdir -p work/paper-01-20261222
unzip -q research/paper/IPVP_GRU_package.zip -d work/paper-01-20261222
python3 work/paper-01-20261222/evidence/tables.py
mkdir -p work/windows
cp research/paper/*.py work/windows/
python3 work/windows/windows.py work/paper-01-20261222
python3 work/windows/verify.py work/paper-01-20261222
```

## Структура исходного снимка

В ZIP с весами каталог имеет вид «режим/seed-номер». Первые два символа режима означают разрешение обучать скрытые связи и вход со смещениями. Каждый из 20 каталогов содержит четыре тензора GRU, два тензора исходного выхода и матрицу повторно подобранного выхода refit_W. Точное соответствие путей представлено в [weights.csv](weights.csv). Массивы NumPy можно открыть с allow_pickle=False. Отдельно в [primary.zip](primary.zip) собраны данные D, доступные сводки и манифесты, сохранённые квитанции, результаты H, I, T–W, Y, Z. В [tables.zip](tables.zip) содержатся таблицы из каталогов анализа. Эти два файла удобны для выборочной работы и частично пересекаются с полной поставкой.

Соберите часть, доступную в Git. Нужны утилиты zstd, tar и unzip. Используйте пустой каталог. Содержимое исходных документов может включать исторические правила запуска. Для чтения результатов запуск экспериментов не требуется.

```sh
set -eu
mkdir -p work
mkdir work/snapshot
cat research/data/research.tar.zst.part* > work/research.tar.zst
for file in work/research.tar.zst research/data/*.tar.zst
do
  zstd -dc "$file" | tar -xf - -C work/snapshot
done
unzip -q research/data/supplement.zip -d work/snapshot
```

## Большие массивы

Откройте [выпуск data-am-20261224](https://github.com/Mitronomik/IPVP/releases/tag/data-am-20261224). В папку `work/release` скачайте [все 27 вложений](DOWNLOADS.md), включая `files.csv.gz`. Два автоматически созданных GitHub архива исходного кода можно пропустить. Если установлен GitHub CLI, все вложения можно скачать одной командой после создания каталога.

```sh
mkdir -p work/release
gh release download data-am-20261224 --repo Mitronomik/IPVP --dir work/release
```

В [archives.csv](archives.csv) поле `destination` разделяет базовые архивы (`git`) и вложения (`release`). Сначала распакуйте базовый набор по инструкции выше. Следующие команды проверят вложения, добавят их к базовому набору и сверят все 145 915 файлов с описью.

```sh
set -eu
python3 research/verify.py work/release
for file in work/release/*.tar.zst
do
  zstd -dc "$file" | tar -xf - -C work/snapshot
done
python3 research/verify.py work/release work/snapshot
```

После распаковки каталог scientific-output содержит первичные выходы. В agent/analysis находятся протоколы, расчёты и промежуточные массивы. В history сохранены уникальные добавления из других рабочих копий. Для файлов со статусом redacted исходный Git-идентификатор дан для происхождения, а SHA-256 относится к открытой копии. Первоначальные квитанции могут ссылаться на старые контрольные суммы и локальные пути. Соответствие исходным квитанциям после обезличивания не предполагается.

Все вложенные архивы распаковываются в одну структуру. Для отдельной серии полезно сначала отфильтровать files.csv.gz по source_path, затем выбрать соответствующие архивы по полю pack. Для базовой части аналогичные сведения есть в included.csv. Контрольные суммы не заменяют независимого повторения опыта.
