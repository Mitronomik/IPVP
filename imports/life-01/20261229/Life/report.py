"""Audit the local pilot and print a descriptive Markdown summary."""
import sys
from pathlib import Path
import numpy as np
import life

folder = Path(sys.argv[1])
paths = sorted(folder.glob("g[0-9][0-9][0-9].json.gz"))
start = life.read(paths[0])
assert start["generation"] == 0
n = len(start["population"])
mse = []
history = []
prev = start
for g, path in enumerate(paths[1:], 1):
    current = life.read(path)
    assert current["generation"] == g and start["seed"] == current["seed"]
    assert len(current["population"]) == len(current["events"]) == n
    assert current["memory"] == ([1] + list(range(g-2,g+1)) if g>4 else list(range(1,g+1)))
    for i, (p, q, e) in enumerate(zip(prev["population"], current["population"], current["events"])):
        assert i == e["line"]
        assert e["parent_n"] == len(p["models"]["life"]["b"])
        assert len(q["models"]["life"]["b"]) == (e["candidate_n"] if e["accepted"] else e["parent_n"]) <= 12
        assert e["accepted"] == (e["fresh"] is not None and life.passes(e["first"],e["fresh"],e["archive"]))
        index = life.OPS.index(e["operation"])
        for j in range(3):
            assert q["attempts"][j] == p["attempts"][j] + int(index == j)
            assert q["wins"][j] == p["wins"][j] + int(index == j and e["accepted"])
        for key in life.MODES:
            assert q["macs"][key] == p["macs"][key] + e["macs"][key]
    mse.append([[e["mse"][k] for k in life.MODES] for e in current["events"]])
    history.append([len(x["models"]["life"]["b"]) for x in current["population"]])
    prev = current

x = np.array(mse)
assert len(x)>0 and np.isfinite(x).all()
cost = np.mean([[p["macs"][k] for k in life.MODES] for p in prev["population"]], axis=0)
print("# Life 0.1 · Отчёт о техническом пилоте")
print(f'\n29 декабря 2026 г. · {n} независимых линий × {len(x)} поколений · начальное число {start["seed"]}. Проверены счётчики, решения о замене и размеры сетей. Число проверенных снимков — {len(paths)}. Это проверка сохранённых записей без повторного обучения.')
print('\n## Ошибка на новых траекториях\n')
print('Каждое поколение проходит две проверки на свежих траекториях. Все поколения, линии и оба закона имеют одинаковый вес. Меньшая среднеквадратичная ошибка (MSE) лучше. Последний столбец показывает, на скольких линиях средняя ошибка Life за весь путь строго ниже ошибки данного контроля.\n')
print('| Метод | Простой закон | Сложный закон | Средняя MSE | Млн MAC на линию | Победы Life |')
print('|---|---:|---:|---:|---:|---:|')
pair = x.mean(axis=(0,3))
for j, method in enumerate(["Life","Фиксированные 3","Фиксированные 12","Рост по правилу"]):
    a,b = x[:,:,j,:].mean(axis=(0,1))
    wins = f'{(pair[:,0]<pair[:,j]).sum()}/{n}' if j else '—'
    print(f'| {method} | {a:.6f} | {b:.6f} | {(a+b)/2:.6f} | {cost[j]/1e6:.2f} | {wins} |')
print('\nMAC — приближённое число умножений с накоплением при обучении и отборе. Не учитываются генератор, экзамен, нелинейные функции и запись файлов. У методов одинаковое суммарное число обновлений, разное число операций.')
print('\n## Изменения в эволюционных линиях\n')
print('| Изменение | Предложено | Принято | Отклонено |\n|---|---:|---:|---:|')
a,w = [np.sum([p[k] for p in prev["population"]],axis=0) for k in ("attempts","wins")]
for k,t,u in zip(["Добавить три нейрона","Сменить скорость обучения","Изменить веса"],a,w):
    print(f'| {k} | {t} | {u} | {t-u} |')
full = np.flatnonzero(np.min(history,axis=1)==12)
if len(full):
    print(f'\nВсе линии достигли потолка в 12 нейронов к поколению {full[0]+1}. Первый переход между законами задан в поколении 13.')
print('\n## Состояние к концу каждой фазы\n')
print('| Поколение | Обучение | Нейроны Life | MSE Life, простой | MSE Life, сложный |\n|---:|---|---:|---:|---:|')
for g in sorted(set([1, *range(12,len(x)+1,12),len(x)])):
    law = ["простой","сложный"][((g-1)//12)%2]
    h = history[g-1]
    a,b=x[g-1,:,0,:].mean(axis=0)
    print(f'| {g} | {law} | {min(h)}–{max(h)} | {a:.6f} | {b:.6f} |')
print('\nМетрики описательные. В каждой линии меняется одна сеть с одним претендентом за поколение. Проверялось повторение двух законов. Перенос на третий, ранее неизвестный закон, и самостоятельное изобретение операций здесь не испытывались.')
print(f'\n[Протокол](PLAN.md) · [Код](life.py) · [Воспроизведение](README.md)\n\nSHA-256 кода Life — `{life.CODE}`. NumPy {start["numpy"]}.')
