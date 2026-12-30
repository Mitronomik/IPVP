# IPVP-D · Архив реализаций на 30 декабря 2026 года

В этой ветке собраны Open‑M, технический пилот Life 0.1 и связанные реализации до Open 34, B65, D-invest-36 и этапа 17 включительно, а также отдельный пилот Open‑M‑P18. У каждой серии сохранены свои файлы, условия проверки и исходные ограничения. Здесь нет общего обученного агента, который объединял бы все эти механизмы.

## Две локальные реализации

### [Open‑M · Адресная память и пересмотр плана](development/D-open-memory-20261230/README.md)

[Агент](development/D-open-memory-20261230/agent.py) · [Планировщик](development/D-open-memory-20261230/planner.py) · [Обучение](development/D-open-memory-20261230/learn.py) · [Перенос весов](development/D-open-memory-20261230/transfer.py) · [Основания](development/D-open-memory-20261230/REVIEW.md) · [Проект протокола](development/D-open-memory-20261230/PROTOCOL.md)

Сохранены 18 исходных файлов вместе с [описью](development/D-open-memory-20261230/SHA256SUMS). Её SHA-256 — `c4d4578ea14723cd0c5bd41ec131ebd9e6e085e87bf5a4898bc16f93306fe3f8`. Программа использует соседние версии Open, включая [Open 34](development/D-open-34-20261229/). Сохраняйте структуру каталогов.

Все 28 технических тестов прошли. Эта папка сохраняет исходную версию до пилота. [Open 35](OPEN35-DRAFT.md) остаётся отдельным черновиком. Статусы «локально» и «регистрации в Git нет» внутри исходных документов описывают момент их подготовки. Архивирование не означает утверждения протоколов.

[Пилот Open‑M‑P18](development/D-open-M-H18-check-20261230/PILOT.md) хранится отдельно. На шести линиях вариант `full` проиграл обоим основным соперникам на каждой линии. Пилот не закрывает полный протокол на 30 линиях. [Исходный коммит пилота](https://github.com/Mitronomik/IPVP/commit/4dec84587e98325f2dbf63fd354eb1cec2a4b1e0).

### [Life 0.1 · Пилот](imports/life-01/20261229/Life/README.md)

[План](imports/life-01/20261229/Life/PLAN.md) · [Программа](imports/life-01/20261229/Life/life.py) · [Снимки g000–g100](imports/life-01/20261229/Life/runs/pilot01/) · [Отчёт](imports/life-01/20261229/Life/PILOT01.md) · [Опись](imports/life-01/20261229/SHA256SUMS)

Сохранены 101 снимок, исходный модуль D0, код проверки и результаты 16 линий. В инструкции локальный путь заменён относительным от корня этой ветки. Пять технических тестов прошли. Отчёт, рассчитанный по сохранённым снимкам, побайтно совпал с исходным. У пилота средняя ошибка 0,065610 против 0,061289 у фиксированной сети с 12 узлами при близком объёме вычислений.

## Связанные версии

| Направление | Где искать код, данные и проверки | Исходный коммит |
|---|---|---|
| D0 | [Исходная среда и модель](development/D-20261228-01/) | [7ae02235](https://github.com/Mitronomik/IPVP/commit/7ae02235516fee3ed666303c1f7e7e47b432b4fd) |
| Open | [Open 34](development/D-open-34-20261229/) и его [зависимости](development/) | [7538d0a8](https://github.com/Mitronomik/IPVP/commit/7538d0a81ee43126c5970b9393630a8b02c8eff6) |
| Циклы B | [B62](cycles/B-20261230-62/), [B63](cycles/B-20261230-63/), [B64](cycles/B-20261230-64/), [B65](cycles/B-20261230-65/) и [предыдущие циклы](cycles/) | [ec02e002](https://github.com/Mitronomik/IPVP/commit/ec02e002f135f4b15eec4920816270d044e0a5e7) |
| D-invest | [33](development/D-invest-33-20261230/), [34](development/D-invest-34-20261230/), [35](development/D-invest-35-20261230/), [36](development/D-invest-36-20261230/) и [зависимости D35](development/D-invest-35-20261230/REPRODUCE.md) | [1af32e70](https://github.com/Mitronomik/IPVP/commit/1af32e70534dbaca99d8edea04bbe619d8608e21) |
| D-routing | [Этап 17](development/D-routing-17-20261230/) | [55010308](https://github.com/Mitronomik/IPVP/commit/55010308d22743db0adb18bc65a6e2177b6862e8) |
| D-temporal | [Этап 17](development/D-temporal-17-20261230/) | [b0f8d1ed](https://github.com/Mitronomik/IPVP/commit/b0f8d1ed212cc1d488a77d7a79d7a4153cc13255) |
| B-depth | [Этап 17](cycles/B-depth-17-20261230/) | [82b5d438](https://github.com/Mitronomik/IPVP/commit/82b5d438eca51e0c521a15188ce72bd143b9b83e) |
| Life | [Life 0.2](imports/life-02/20261229/), [Life-H17](imports/life-h17/20261230/), [рабочий модуль](imports/life-h17/20261230/runtime.py) | [ae8b42e0](https://github.com/Mitronomik/IPVP/commit/ae8b42e089c5888a982ea41ac5952cc432d2f04f) |
| Сводные проверки | [Этап 17](parallel/20261230/round-17/README.md) и [предыдущие этапы](parallel/) | [bb3bd2f3](https://github.com/Mitronomik/IPVP/commit/bb3bd2f3a794351781ff600f6391d062122c127d) |

Для компактной памяти B64 достаточно [runtime64.py](cycles/B-20261230-64/src/runtime64.py) и соответствующей [таблицы](cycles/B-20261230-64/results/rule_640.hex) с исходным расположением файлов. Код хранит действие последовательности. По нему нельзя восстановить отдельные события. Open‑M хранит журнал наблюдений отдельно.

## Проверка без исследовательских запусков

Запускайте команды из корня этой ветки в окружении, указанном в документации соответствующей реализации. Общая проверка охватывает корневую опись и описи в `imports`. Для Open‑M и других каталогов в `development` используются собственные описи.

```sh
set -e
export LC_ALL=C OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B tools/verify.py
(
  cd development/D-open-memory-20261230
  shasum -a 256 -c SHA256SUMS
  python3 -B -m unittest discover -v
)
(
  cd imports/life-01/20261229/Life
  python3 -B -m unittest -v test_life
  python3 -B report.py runs/pilot01 | cmp - PILOT01.md
)
```

[Исходный обзор Open](https://github.com/Mitronomik/IPVP/blob/7538d0a81ee43126c5970b9393630a8b02c8eff6/README.md) · [Обзор основной ветки на B64](https://github.com/Mitronomik/IPVP/blob/bb3bd2f3a794351781ff600f6391d062122c127d/README.md) · [Исследования D–AM](research/README.md)
