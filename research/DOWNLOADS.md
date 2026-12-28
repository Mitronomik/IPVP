# Скачать данные по отдельным экспериментам

[Весь выпуск](https://github.com/Mitronomik/IPVP/releases/tag/data-am-20261224) · [Опись файлов](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/files.csv.gz) · [SHA-256](releases.sha256) · [Как восстановить всё](RESTORE.md)

## Как найти нужные данные

1. Для проверки статьи начните с [материалов рукописи](paper/) и [весов 20 GRU](GRU-20.zip). Для исходных результатов обучения в таблице ниже найдите строки с `gru-trainability` и `ipvp-g`.
2. Для другой серии скачайте опись `files.csv.gz`. Найдите в столбце `source_path` нужный эксперимент. Столбец `pack` указывает имя архива без расширения. Одна серия может включать и результаты в `scientific-output`, и их анализ в `agent/analysis`.
3. Если архива нет в таблице, он входит в [базовый набор](data/). Для проверки скачанных файлов используйте [инструкцию](RESTORE.md).

## Вложения выпуска до AM включительно

26 архивов содержат 141 773 файла. Отдельно доступна [опись всех 145 915 файлов](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/files.csv.gz), включая базовый набор из 4 142 файлов. Размеры указаны в десятичных МБ. Для смешанных архивов приведены самые крупные по числу файлов каталоги.

| Скачать архив | Основные каталоги | Файлов | МБ |
|---|---|---:|---:|
| [ab-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ab-arrays.tar.zst) | `agent/analysis/ipvp-ab-001` | 16 | 74,05 |
| [ad-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ad-arrays.tar.zst) | `agent/analysis/ipvp-ad-001` | 26 | 97,49 |
| [ae-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ae-arrays.tar.zst) | `agent/analysis/ipvp-ae-001` | 72 | 624,22 |
| [af-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/af-arrays.tar.zst) | `agent/analysis/ipvp-af-001` | 21 | 80,20 |
| [ag-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ag-arrays.tar.zst) | `agent/analysis/ipvp-ag-001` | 196 | 25,71 |
| [ah-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ah-arrays.tar.zst) | `agent/analysis/ipvp-ah-001` | 23 | 12,37 |
| [aj-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/aj-arrays.tar.zst) | `agent/analysis/ipvp-aj-001` | 75 | 26,06 |
| [am-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/am-arrays.tar.zst) | `agent/analysis/ipvp-am-001` | 191 | 83,59 |
| [early-checks.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/early-checks.tar.zst) | `implementation-evidence/h-pd-003`, `software-evidence/h-pd-002-model-software-validation-001` и ещё 3 | 1 671 | 13,25 |
| [gru-trainability.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/gru-trainability.tar.zst) | `scientific-output/gru-trainability` | 8 163 | 26,79 |
| [h-pd-002.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/h-pd-002.tar.zst) | `scientific-output/h-pd-002` | 26 633 | 23,70 |
| [h-pd-003.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/h-pd-003.tar.zst) | `scientific-output/h-pd-003` | 92 179 | 89,22 |
| [ipvp-af.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-af.tar.zst) | `scientific-output/ipvp-af` | 18 | 290,62 |
| [ipvp-f3-seeds.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-f3-seeds.tar.zst) | `scientific-output/ipvp-f3` | 1 449 | 205,04 |
| [ipvp-g-01.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-g-01.tar.zst) | `scientific-output/ipvp-g` | 1 448 | 205,04 |
| [ipvp-g-10.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-g-10.tar.zst) | `scientific-output/ipvp-g` | 1 668 | 205,08 |
| [ipvp-g-train.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-g-train.tar.zst) | `scientific-output/ipvp-g` | 162 | 540,71 |
| [ipvp-n.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-n.tar.zst) | `scientific-output/ipvp-n` | 24 | 113,75 |
| [ipvp-s.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-s.tar.zst) | `scientific-output/ipvp-s` | 18 | 158,97 |
| [ipvp-x.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ipvp-x.tar.zst) | `scientific-output/ipvp-x` | 67 | 44,09 |
| [other-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/other-arrays.tar.zst) | `agent/analysis/ipvp-al-001`, `agent/analysis/ipvp-m-001` и ещё 9 | 156 | 27,98 |
| [results-a.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/results-a.tar.zst) | `scientific-output/ipvp-am`, `scientific-output/ipvp-aj` и ещё 8 | 237 | 14,43 |
| [results-b.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/results-b.tar.zst) | `scientific-output/ipvp-f3`, `scientific-output/ipvp-e` и ещё 18 | 682 | 185,06 |
| [ro-cert-external.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ro-cert-external.tar.zst) | `scientific-output/ro-cert-external` | 4 975 | 20,45 |
| [ro-cert-seeds.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/ro-cert-seeds.tar.zst) | `scientific-output/ro-cert` | 1 581 | 210,96 |
| [s-arrays.tar.zst](https://github.com/Mitronomik/IPVP/releases/download/data-am-20261224/s-arrays.tar.zst) | `agent/analysis/ipvp-s-001` | 22 | 76,70 |
