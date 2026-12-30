"""External recorder. All time stamps here count answered commands starting at one."""

import json
import numpy as np
from agent16 import Agent, GROUPS, RATE, SPACE, loss, rng
from world16 import World

FIELDS = (
    "borrowed",
    "correct",
    "kept",
    "available",
    "stale",
    "repaired",
    "novel",
    "two_sources",
    "assembled",
    "delta_a",
    "delta_b",
    "mse32",
    "edge",
    "delta_edge",
    "useful_edge",
    "mse64",
    "pair_kept",
    "exact_keys",
    "wrong_sign_all",
)
METRICS = (
    "life",
    "early",
    "late",
    "return32",
    "alarms",
    "detected",
    "used",
    "skips",
    "peak",
    "width",
    "max_width",
    "archive",
    "steps",
    "end_storage",
)


def matches(a, b):
    return float(np.sum((a - b) ** 2) / np.sum(b**2)) <= 0.1


def exam(w, j, g, at, prior, seen):
    keys = w.sets[j]
    x = rng(w.seed, 194, j).uniform(-1, 1, (256, 4))
    y = w.mean(j, x)
    e = loss(g.predict(x), y)
    if at == 64:
        right = bool(g.edge and {g.keys[q] for q in g.edge} == set(keys[:2]))
        delta = loss(g.predict(x, "link"), y) - e
        return dict(
            edge=right, delta_edge=delta, useful_edge=right and delta >= 0.02, mse64=e
        )

    def accurate(k):
        return (
            k in keys
            and k in g.keys
            and matches(g.block(g.keys.index(k)), w.weight(j, k))
        )

    def borrowed(k):
        if k not in g.keys:
            return 0
        i = g.keys.index(k)
        s = g.src[i]
        if not s or s not in prior:
            return 0
        source = prior[s]
        assert k in source.keys and np.array_equal(
            source.block(source.keys.index(k)), g.block(i)
        )
        return s

    def stale(k):
        return bool(borrowed(k) and matches(g.block(g.keys.index(k)), w.w[k]))

    kept = [borrowed(k) if accurate(k) else 0 for k in keys[:2]]
    avail = sum(
        any(
            k in m.keys and matches(m.block(m.keys.index(k)), w.weight(j, k))
            for m in prior.values()
        )
        for k in keys[:2]
    )
    different = all(kept) and kept[0] != kept[1]
    novel = frozenset(g.keys) not in seen
    exact = set(keys) == set(g.keys)
    deltas = [loss(g.predict(x, k), y) - e for k in keys[:2]]
    assembled = (
        different and novel and exact and accurate(keys[2]) and min(deltas) >= 0.02
    )
    return dict(
        borrowed=sum(bool(s) for s in g.src),
        correct=sum(bool(borrowed(k)) and accurate(k) for k in g.keys),
        kept=sum(bool(v) for v in kept),
        available=avail,
        stale=stale(keys[2]),
        repaired=accurate(keys[2]),
        novel=novel,
        two_sources=different,
        assembled=assembled,
        delta_a=deltas[0],
        delta_b=deltas[1],
        mse32=e,
        pair_kept=all(kept),
        exact_keys=exact,
        wrong_sign_all=sum(stale(k) for k in keys),
    )


def trial(w, net, groups=GROUPS, factory=Agent):
    n = len(w.x)
    err = np.empty((len(groups), n))
    width = np.empty_like(err, dtype=np.int16)
    events = []
    metrics = []
    weights = []
    tests = []
    starts = {t: j for j, t in enumerate(w.cuts[:-1])}
    for p, mode in enumerate(groups):
        a = factory(mode, net)
        seen = set()
        alarms = []
        rows = []
        for t, (x, y) in enumerate(zip(w.x, w.y)):
            if t in starts:
                j = starts[t]
                prior = dict(a.bank)
                history = seen.copy()
            pred, (alarm, saved, change) = a.step(x, y)
            err[p, t] = np.mean((pred - w.target[t]) ** 2)
            width[p, t] = a.g.width
            seen.add(frozenset(a.g.keys))
            if alarm:
                alarms.append(t)
            if alarm or change:
                events.append(
                    [
                        p,
                        t + 1,
                        int(alarm),
                        int(saved),
                        int(change),
                        len(a.g.keys),
                        sum(bool(s) for s in a.g.src),
                        int(bool(a.g.edge)),
                        a.used,
                    ]
                )
                if p == 0:
                    weights.append([t + 1, a.g.dump()])
            at = t - w.cuts[j] + 1
            if 4 <= j < 10 and at in (32, 64):
                score = exam(w, j, a.g, at, prior, history)
                if at == 32:
                    rows.append(score)
                else:
                    rows[-1].update(score)
        tests.append([[row[k] for k in FIELDS] for row in rows])

        def segment(idx, start, stop):
            return (
                np.mean([err[p, s + start : s + stop].mean() for s in w.cuts[idx]])
                if rows
                else 0.0
            )

        detected = sum(any(s <= q < s + 24 for q in alarms) for s in w.cuts[1:-1])
        metrics.append(
            [
                err[p].mean(),
                segment(slice(4, 10), 0, 32),
                segment(slice(4, 10), 64, 96),
                segment(slice(10, 12), 0, 32),
                len(alarms),
                detected,
                a.used,
                a.skips,
                a.peak,
                width[p].mean(),
                width[p].max(),
                len(a.bank),
                n,
                a.storage(),
            ]
        )
        assert a.used <= RATE * n and a.peak <= SPACE and np.isfinite(err[p]).all()
    return dict(
        cuts=w.cuts,
        sets=np.array([list(k) + [-1] * (3 - len(k)) for k in w.sets]),
        err=err.astype(np.float32),
        width=width,
        events=np.array(events, dtype=np.int64),
        metrics=np.asarray(metrics),
        exam=np.asarray(tests, dtype=float).reshape(len(groups), -1, len(FIELDS)),
        weights=np.frombuffer(
            json.dumps(weights, separators=(",", ":"), allow_nan=False).encode(),
            dtype=np.uint8,
        ),
    )


def series(seed, mode, net):
    out = {}
    for i in range(12):
        data = trial(World(seed + 5000 + i, mode), net)
        out.update({f"{i}_{k}": v for k, v in data.items()})
    return out
