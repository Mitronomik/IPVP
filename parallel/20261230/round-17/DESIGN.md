# Этап 17 · До начала обучения

30 декабря 2026 года · [Срез восьми веток](sources.json) · [Этап 16](https://github.com/Mitronomik/IPVP/tree/47d86ab3e74e309bfc96eabba57e1a8843fd24de/parallel/20261230/round-16) · [Предыдущие 27 источников](https://github.com/Mitronomik/IPVP/blob/47d86ab3e74e309bfc96eabba57e1a8843fd24de/parallel/20261230/round-16/sources.json)

**Способна ли сеть сохранять полезные результаты собственных проб и на их основе улучшать последующие решения о росте при ограниченном бюджете?**

| Ветка | Протокол | Программа |
|---|---|---|
| Life-H17 | [14d4cab7](https://github.com/Mitronomik/IPVP/blob/14d4cab71e766b1783b7c097afdefe5eb4a6a954/imports/life-h17/20261230/PROTOCOL.md) | [86147258](https://github.com/Mitronomik/IPVP/blob/8614725830758279f85f5e696a2cf0852ee44dbc/imports/life-h17/20261230/life17.py) |
| D-routing-17 | [b27c8132](https://github.com/Mitronomik/IPVP/blob/b27c81320850ecc1cffeaff683905c7ba3e68242/development/D-routing-17-20261230/PROTOCOL.md) | [1036ea9c](https://github.com/Mitronomik/IPVP/blob/1036ea9c8ad54273f39db0281f3eb79e8415c062/development/D-routing-17-20261230/route17.py) |
| D-temporal-17 | [6ce5781d](https://github.com/Mitronomik/IPVP/blob/6ce5781d33b9ea6e5cdc1bb2345dd091854550c7/development/D-temporal-17-20261230/PROTOCOL.md) | [4b2d009f](https://github.com/Mitronomik/IPVP/blob/4b2d009f997c4c4e6bf0f43ba9048ee6dd2ec90d/development/D-temporal-17-20261230/time17.py) |
| B-depth-17 | [796c4aaf](https://github.com/Mitronomik/IPVP/blob/796c4aafc9f24aa2309e739305db3a7333be7005/cycles/B-depth-17-20261230/PROTOCOL.md) | [a08a131b](https://github.com/Mitronomik/IPVP/blob/a08a131b9659136180896b3610230c0dd01336b9/cycles/B-depth-17-20261230/depth17.py) |

У каждой сети одна непрерывная история с пятью решениями. Контроллер видит только результат выполненного маршрута. Первую пробу в экспериментальных режимах задаём, следующие четыре решения свободны в пределах меню и ширины. Три сопутствующих анализа выполняются параллельно на общей первой выборке. Вторая выборка отдельно проверяет правила допуска, повторный запуск тех же программ проверяет только воспроизводимость.

## Влияние прежних результатов

- [Life-H16-S](https://github.com/Mitronomik/IPVP/tree/7c6e4d9253779f2cab2ffcafcf4b895805c2f8f2/imports/life-h16-s/20261230) отделил информативность мутации от экономической пользы пробы. Здесь испытуемая сеть может наследовать выполненные обновления. Проверка обязательной T разделена с выбором момента её запуска.
- [D-routing-16](https://github.com/Mitronomik/IPVP/tree/07873b646dd6a8f0e4eeab782c3d6d5d6df2e57e/development/D-routing-16-20261230), [D-temporal-16](https://github.com/Mitronomik/IPVP/tree/dffc29b04247ffbdb40075fb360637971b859d85/development/D-temporal-16-20261230) и [B-depth-16](https://github.com/Mitronomik/IPVP/tree/5d800493bd6976c85387e636967710531e7ce98a/cycles/B-depth-16-20261230) требуют простых конкурентов, цены каждой пробы и различения отбора и эффекта механизма.
- [№ 60](https://github.com/Mitronomik/IPVP/blob/47d86ab3e74e309bfc96eabba57e1a8843fd24de/cycles/B-20261230-60/decision.md), [№ 61](https://github.com/Mitronomik/IPVP/blob/47d86ab3e74e309bfc96eabba57e1a8843fd24de/cycles/B-20261230-61/decision.md) и [D-invest-32](https://github.com/Mitronomik/IPVP/tree/4288d273d8f28f82cbf7ec15b8bb086a81a93061/development/D-invest-32-20261230) мотивируют контроль с подменой данных, короткую и длинную паузы со сменой и сохранением закона. Это новые задачи в симуляторе D0. Успех на одном сроке не гарантирует переноса.
- [D0](https://github.com/Mitronomik/IPVP/tree/7ae02235516fee3ed666303c1f7e7e47b432b4fd/development/D-20261228-01) задаёт малую рекуррентную сеть и мир. [D-open](https://github.com/Mitronomik/IPVP/tree/7538d0a81ee43126c5970b9393630a8b02c8eff6/development/D-open-34-20261229) указывает на систематические пропуски при избирательном сборе. В обучении H17 маршрут выбирается случайно из доступных. Для обучения используется последствие одного исполнения, экзамены и альтернативные продолжения не выдаются.

Порог допуска и семейства сравнений определяет [Life-H17](https://github.com/Mitronomik/IPVP/blob/14d4cab71e766b1783b7c097afdefe5eb4a6a954/imports/life-h17/20261230/PROTOCOL.md). Код рабочего режима будет применён к подтверждённым возможностям после повторов и сверки. Допуск к переносу весов после оплаченной пробы отдельно от допуска автоматически покупать пробы.
