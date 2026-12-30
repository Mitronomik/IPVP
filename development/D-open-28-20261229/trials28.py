"""Private simulator. Route feedback is independent of which forecast is issued."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent28 import (
    JOBS,
    METHODS,
    MARGIN,
    BUDGET,
    PRICES,
    PATHS,
    Task,
    rng,
    world,
    request,
    damage,
    routes,
    save,
    features,
    fit,
    inputs,
    predict,
    buy,
    Policy,
)
from world19 import mean, unit


def fresh(seed, pos, words, task):
    """Replay the law of problem() and use a separate RNG for four extra points."""
    r = rng(seed, 611, int(pos))
    w = words[int(r.integers(6))]
    r.uniform(-1, 1, (192, 4))
    mat = np.stack(
        [unit(r, 2) * (0.2 if j < len(w) - 1 else 1.0) for j in range(len(w))]
    )
    axis = int(r.integers(4))
    base = r.normal(0, 0.27, (4, 2))
    assert np.array_equal(mean(task.x, w, axis, base, mat), task.target)
    r = rng(seed, 282, int(pos))
    x = r.uniform(-1, 1, (4, 4))
    return x, mean(x, w, axis, base, mat) + r.normal(0, 0.06, (4, 2))


def extra(task, j, x, y):
    choices = [((int(j), k),) for k in range(4)]
    scores, _ = task.window.scores(choices)
    graph = task.window.fit(choices[int(scores.argmin())])
    return float(np.mean((graph.predict(x) - y) ** 2)), float(
        np.mean((graph.predict(task.x[:48]) - task.y[:48]) ** 2)
    )


def distractor(seed, words):
    # Independent tasks. Random order carries no information on the current two graphs.
    bank = []
    for i in range(32):
        pos = 50000 + i
        task = Task(seed, pos, words)
        x, y = fresh(seed, pos, words, task)
        bank.append([extra(task, j, x, y)[0] for j in (0, 1)])
    return np.array(bank)


def offers(seed, n):
    r = rng(seed, 283)
    return np.column_stack(
        (
            r.integers(2, size=n),
            r.choice(PRICES, size=n),
            r.integers(32, size=n),
            r.integers(2, size=n),
        )
    ).astype(np.int8)


def unrelated(bank, offer):
    return bank[offer[2], :: 1 - 2 * int(offer[3])]


def train(seed, good, out):
    source = seed + 700000
    words, _, layouts, *_ = world(source)
    bank = distractor(source, words)
    offer = offers(source, 1920)
    rows = []
    records = []
    fs = []
    targets = []
    for i in range(4):
        a = routes(seed)[0]
        r = rng(source, 284, i)
        t = 0
        while t < 480:
            layout = int(r.integers(5))
            length = int(r.integers(6, 66))
            for _ in range(min(480 - t, length)):
                pos = i * 480 + t
                task = Task(source, pos, words)
                move = a.choose(task.query, *task.random)
                fs.append(features(a))
                rows.append(move)
                ids = layouts[layout, list(move[:2])]
                o = offer[pos]
                if o[0] == good:
                    x, y = fresh(source, pos, words, task)
                    check = [extra(task, j, x, y)[0] for j in ids]
                else:
                    check = unrelated(bank, o)
                chosen = int(check[1] < check[0])
                observed = [task.read(j)[0] for j in ids]
                a.observe(observed, task.base)
                records.append(
                    [layout, task.query, task.base, *task.random, *check, *observed]
                )
                targets.append(
                    [
                        float(observed[0] - observed[1] >= MARGIN),
                        observed[0] - observed[chosen],
                    ]
                )
                t += 1
        save(out, f"train{i}", a)
    f = np.array(fs)
    y = np.array(targets)
    nets = []
    for k in range(3):
        data = inputs(f, offer[:, 0], only=k == 2)
        label = rng(seed, 285).permutation(y, axis=0) if k == 1 else y
        net, curve = fit(seed, data, label)
        nets.append(net)
        out[f"curve{k}"] = curve
        for j, v in enumerate(net):
            out[f"net{k}_{j}"] = v
    avg = np.array([y[offer[:, 0] == k, 1].mean() for k in range(2)])
    out.update(
        trainwords=np.array(words),
        trainbank=bank,
        trainoffers=offer,
        trainrows=np.array(rows, np.int8),
        trainrecords=np.array(records),
        trainlabels=y,
        trainavg=avg,
    )
    return nets, avg


def policies(nets, avg, f, offer, good, checks, sham, fitloss):
    """Offer one paid callback. No evaluation labels or later outcomes are arguments."""
    n = len(f)
    rates = np.array([predict(nets[0], inputs(f, np.full(n, j))) for j in range(2)])
    pred = [predict(net, inputs(f, offer[:, 0], k == 2)) for k, net in enumerate(nets)]
    events = np.zeros((n, len(METHODS), 2), np.int8)
    left = [BUDGET] * len(METHODS)
    main = Policy(nets[0])
    for t, (channel, price, *_) in enumerate(offer):
        price = int(price)

        def read():
            return checks[t] if channel == good else sham[t]

        choice, paid, _, _ = main.choose(f[t], channel, price, read)
        events[t, 0] = paid, choice
        for k in (2, 3, 4, 5, 6, 11):
            if k == 2:
                ask = True
            elif k == 3:
                ask = buy(pred[0][t, 1], 1, left[k])
            elif k in (4, 5):
                ask = buy(pred[k - 3][t, 1], price, left[k])
            elif k == 6:
                ask = bool(f[t, 0] and price == 1 and channel == avg.argmax())
            else:
                ask = buy(pred[0][t, 1], price, left[k])
            if ask and left[k] >= price:
                left[k] -= price
                pair = (
                    read() if k != 11 else (sham[t] if channel == good else checks[t])
                )
                events[t, k] = 1, int(pair[1] < pair[0])
        events[t, 10, 1] = int(fitloss[t, 1] < fitloss[t, 0])
    assert main.left == left[11]
    return events, rates, pred


def life(seed):
    good = int(rng(seed, 286).integers(2))
    z = dict(good=good)
    nets, avg = train(seed, good, z)
    words, c, layouts, h, L, w = world(seed)
    n = c[-1]
    bank = distractor(seed, words)
    offer = offers(seed, n)
    sham = np.array([unrelated(bank, o) for o in offer])
    ledger = np.full((n, 6, 4), np.nan)
    obs = np.empty((n, 6))
    rows = np.empty((6, n, 3, 4), np.int8)
    groups = [list(routes(seed)) for _ in PATHS]
    states = np.empty((6, n, 21))
    for t in range(n):
        task, pos = request(seed, t, c, h, words)
        obs[t] = [pos, task.key, task.query, task.base, *task.random]
        x, y = fresh(seed, pos, words, task)
        if t == c[4]:
            for k, a in enumerate(groups[4]):
                save(z, f"pre{k}", a)
                (groups[4][k], _), z[f"fault{k}"] = damage(a, layouts[2], h)
        if t == c[5]:
            for k, a in enumerate(groups[0]):
                save(z, f"C{k}", a)
                save(z, f"F{k}", groups[4][k])
        for r, group in enumerate(groups):
            layout = layouts[w[r, t]]
            for k, a in enumerate(group):
                move = a.choose(task.query, *task.random)
                assert move[0] != move[1]
                rows[r, t, k] = move
                if k == 0:
                    states[r, t] = features(a)
                ids = layout[list(move[:2])]
                for j in ids:
                    if np.isnan(ledger[t, j, 0]):
                        ledger[t, j] = [*task.read(j), *extra(task, j, x, y)]
                a.observe(ledger[t, ids, 0].tolist(), task.base)
    logs = []
    for r, group in enumerate(groups):
        for k, a in enumerate(group):
            save(z, f"end{r}_{k}", a)
        ids = layouts[w[r, :, None], rows[r, :, 0, :2]]
        pair = ledger[np.arange(n)[:, None], ids]
        logs.append(
            policies(
                nets, avg, states[r], offer, good, pair[:, :, 2], sham, pair[:, :, 3]
            )
        )
    events, rates, pred = map(np.asarray, zip(*logs))
    z.update(
        words=np.array(words),
        cuts=c,
        layouts=layouts,
        h=h,
        L=L,
        worlds=w.astype(np.int8),
        obs=obs,
        ledger=ledger,
        rows=rows,
        bank=bank,
        offers=offer,
        events=events,
        rates=rates,
        pred=pred,
    )
    return z


def run(seed, folder, verify):
    z = life(seed)
    path = folder / f"life{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as archive:
            assert set(z) == set(archive.files)
            for k, v in z.items():
                np.testing.assert_array_equal(v, archive[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **z)
    print(path, len(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(run, seed, args.folder, args.verify) for seed in JOBS]
        for j in jobs:
            j.result()
