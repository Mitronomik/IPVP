"""Private simulator. Shared source memory, independent transfer problem."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent29 import (
    JOBS,
    N,
    PATHS,
    METHODS,
    base,
    rng,
    Task,
    world,
    save,
    features,
    fresh,
    unrelated,
    distractor,
    offers,
    fit_record,
    predict,
    inputs,
    evidence,
    update,
    fit as fit_net,
    estimates,
    bellman,
    Controller,
)


def loss(pair, y):
    return np.mean((pair - y) ** 2, axis=(1, 2))


def source(seed, words, pos, a, layout, old):
    task = Task(seed, pos, words)
    move = a.choose(task.query, *task.random)
    x, y = fresh(seed, pos, words, task)
    ids = layout[list(move[:2])]
    assert move[0] != move[1]
    graphs = [fit_record(words[j], task.x[:48], task.y[:48]) for j in ids]
    pred = np.stack([g.predict(np.vstack([task.x, x])) for g in graphs])
    observed = loss(pred[:, 48:64], task.y[48:])
    legacy = float(predict(old, inputs(features(a), 0))[1])
    other = float(predict(old, inputs(features(a), 1))[1])
    log = [task.query, task.base, *task.random, *observed, legacy, other]
    a.observe(observed.tolist(), task.base)
    return move, log, (pred, task, y)


def sample(seed, pos, pack):
    pred, task, y = pack
    r = rng(seed, 292, pos)
    order = r.permutation(48)
    return order, int(r.integers(2)), r.normal(0, 0.06, (196, 2)), float(r.random())


def condition(mode, t, cut, q):
    if mode == "N":
        return -1, 1.0
    high = (mode == "L" and t >= cut) or (mode == "E" and t < cut)
    steady = mode in ("U", "S")
    chance = 0.45 if high else (0.27 if steady else 0.15)
    k = (
        0
        if q < chance
        else (1, 4, 16, 48)[min(3, int(4 * (q - chance) / (1 - chance)))]
    )
    return k, 1.0 if high else (0.75 if steady else 0.45)


def problem(pack, random, k, scale, sign=None):
    pred, task, extra = pack
    order, target, noise, _ = random
    if sign is not None:
        target = sign
    if k < 0:
        graphs = pred
        y = np.vstack((task.y, task.target[64:], extra))
    else:
        mid = (pred[0] + pred[1]) * 0.5
        graphs = mid[None] + scale * (pred - mid[None])
        graphs[:, order[k:]] = mid[order[k:]]
        y = graphs[target] + noise
        y[64:192] = graphs[target, 64:192]
    seen = np.mean((graphs[0, :48] - graphs[1, :48]) ** 2)
    gap = np.mean((scale * (pred[0, :48] - pred[1, :48])) ** 2)
    return np.array(
        [
            *loss(graphs[:, :48], y[:48]),
            seen,
            gap,
            *loss(graphs[:, 192:], y[192:]),
            *loss(graphs[:, 48:64], y[48:64]),
            *loss(graphs[:, 64:192], y[64:192]),
        ]
    )


def timeline(seed, i):
    r = rng(seed, 293, i)
    plan = [0] * int(r.integers(12, 35))
    while len(plan) < N:
        plan.extend([int(r.integers(5))] * int(r.integers(10, 65)))
    return np.array(plan[:N], np.int8), int(r.integers(128, 193))


def tables(net, x, data, price):
    g = estimates(net, x) * (0.02 + data[:, 3, None])
    gain = g[:, 1] + np.where(data[:, 1] < data[:, 0], np.minimum(0.0, g[:, 0]), 0.0)
    return bellman(gain, price)


def train(seed, good, out):
    s = seed + 700000
    words, _, layouts, *_ = world(s)
    bank = distractor(s, words)
    offer = offers(s, 6 * N)
    xs = []
    labels = []
    rows = []
    records = []
    data = []
    for i, mode in enumerate(("L", "E", "U", "S", "S", "N")):
        a, old, _ = base(seed)
        plan, cut = timeline(s, i)
        trust = np.full(2, 0.5)
        for t in range(N):
            pos = i * N + t
            move, log, pack = source(s, words, pos, a, layouts[plan[t]], old)
            random = sample(s, pos, pack)
            k, scale = condition(mode, t, cut, random[-1])
            v = problem(pack, random, k, scale)
            j = int(offer[pos, 0])
            channel = good ^ int(mode == "S" and t >= cut)
            probe = v[4:6] if j == channel else unrelated(bank, offer[pos])
            xs.append(evidence(v[:2], v[2], v[3], trust[j]))
            fit = int(v[1] < v[0])
            paid = int(probe[1] < probe[0])
            obs = v[6:8]
            labels.append(
                [
                    (obs[0] - obs[fit]) / (0.02 + v[3]),
                    (obs[fit] - obs[paid]) / (0.02 + v[3]),
                ]
            )
            update(trust, j, probe, obs)
            rows.append(move)
            records.append([*log, plan[t], channel, k, scale])
            # No clean test losses or unpaid alternative probe in training records.
            data.append([*v[:4], *probe, *obs])
        save(out, f"train{i}", a)
    x, y, d = map(np.asarray, (xs, labels, data))
    nets = []
    for idx, target in enumerate((y, rng(seed, 294).permutation(y, axis=0))):
        net, curve = fit_net(seed, x, target)
        V = tables(net, x, d, offer[:, 1])
        nets.append((net, V))
        out[f"curve{idx}"] = curve
        out[f"future{idx}"] = V[-1]
        for j, v in enumerate(net):
            out[f"net{idx}_{j}"] = v
    out.update(
        trainwords=np.array(words),
        trainbank=bank,
        trainoffers=offer,
        trainrows=np.array(rows, np.int8),
        trainrecords=np.array(records),
        traindata=d,
        trainlabels=y,
        trust=trust,
    )
    return nets, trust


def evaluate(data, offer, bank, channels, records, nets, trust):
    events = np.empty((len(PATHS), N, len(METHODS), 3), np.int16)
    traces = np.empty((len(PATHS), N, 5))
    for r in range(len(PATHS)):
        policies = [
            Controller(*nets[int(name == "shuffle")], trust, method=name)
            for name in METHODS
        ]
        for t, v in enumerate(data[r]):
            o = offer[t]
            j = int(o[0])

            def check():
                return v[4:6] if j == channels[r, t] else unrelated(bank, o)

            for m, policy in enumerate(policies):
                before = policy.trust.copy()
                result = policy.choose(
                    v[:2], v[2], v[3], j, o[1], check, records[t, 6 + j]
                )
                events[r, t, m] = result[:3]
                if not m:
                    traces[r, t] = [*before, *result[3:]]
                policy.observe(v[6:8])
    return events, traces


def diagnostic(twins, nets, trust, good):
    events = np.empty((N, 3, 2, 2), np.int8)
    for t, batch in enumerate(twins):
        for r, v in enumerate(batch):
            for m in range(2):
                policy = Controller(*nets[m], trust, "shuffle" if m else "plan")
                result = policy.choose(v[:2], v[2], v[3], good, 1, lambda: v[4:6])
                events[t, r, m] = result[:2]
    return events


def life(seed):
    a, old, good = base(seed)
    z = dict(good=good)
    nets, trust = train(seed, good, z)
    words, _, layouts, *_ = world(seed)
    plan, cut = timeline(seed, 6)
    offer = offers(seed, N)
    bank = distractor(seed, words)
    rows = []
    records = []
    data = np.empty((len(PATHS), N, 10))
    twins = np.empty((N, 3, 10))
    design = np.empty((len(PATHS), N, 3))
    channels = np.full((len(PATHS), N), good, np.int8)
    channels[3, cut:] = 1 - good
    for t in range(N):
        move, log, pack = source(seed, words, t, a, layouts[plan[t]], old)
        rows.append(move)
        records.append(log)
        random = sample(seed, t, pack)
        for r, mode in enumerate(PATHS):
            k, scale = condition(mode, t, cut, random[-1])
            data[r, t] = problem(pack, random, k, scale)
            design[r, t] = [k, scale, random[1] if k >= 0 else -1]
        for i, (k, sign) in enumerate(((48, 1), (0, 0), (0, 1))):
            twins[t, i] = problem(pack, random, k, 1.0, sign)
    save(z, "end", a)
    records = np.array(records)
    events, traces = evaluate(data, offer, bank, channels, records, nets, trust)
    z.update(
        words=np.array(words),
        layouts=layouts,
        plan=plan,
        cut=cut,
        offers=offer,
        bank=bank,
        channels=channels,
        records=records,
        rows=np.array(rows, np.int8),
        data=data,
        design=design,
        twins=twins,
        paired=diagnostic(twins, nets, trust, good),
        events=events,
        traces=traces,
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
