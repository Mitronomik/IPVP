"""External instrumentation. Learning receives no information from these functions."""

import numpy as np
from agent18 import Search, GROUPS, make, RATE, SPACE, HORIZON, extended, loss
from world18 import World

FIELDS = (
    "life",
    "early",
    "spent",
    "steps",
    "skips",
    "peak",
    "alarms",
    "detected",
    "width",
    "max_width",
    "bank",
    "eligible",
    "opened",
    "adopted",
    "repairs",
    "swaps",
    "updates",
    "delta",
)
CHECK = (
    "t",
    "short",
    "wide",
    "opened",
    "initial",
    "estimate",
    "fee",
    "gain",
    "cost",
    "kind",
    "late",
    "observed_gain",
)


def inspect(a, w, t, event):
    act, op, opened, initial, estimate, fee, _, cost, base, short = event
    data = np.asarray(a.buf)
    graph, code = extended(
        data[:, :4],
        data[:, 4:],
        a.bank,
        max(16, 2 * ((a.age + 7) // 8)),
        short,
        act,
        base,
    )
    if opened:
        assert code == op and graph.dump() == a.g.dump()
    x = w.x[t : t + HORIZON]
    target = w.target[t : t + HORIZON]
    p, q = short.predict(x), graph.predict(x)
    gain = loss(p, target) - loss(q, target)
    obs = loss(p, w.y[t : t + HORIZON]) - loss(q, w.y[t : t + HORIZON])
    j = np.searchsorted(w.cuts, t - 1, side="right") - 1
    return [
        t,
        act,
        code,
        opened,
        initial,
        estimate,
        fee,
        gain,
        cost,
        w.kinds[j],
        j >= 22,
        obs,
    ]


def record(w, net, groups=GROUPS, factory=make):
    metrics = []
    tests = []
    events = []
    graphs = []
    trace = []
    feedback = []
    by_segment = []
    n = len(w.x)
    for p, name in enumerate(groups):
        a = factory(name, net, w.seed)
        err = np.empty(n)
        width = np.empty(n, int)
        alarms = []
        eligible = opened = adopted = repairs = swaps = 0
        for t, (x, y) in enumerate(zip(w.x, w.y), 1):
            if isinstance(a, Search):
                pred, (alarm, saved, edit), event, done = a.step(x, y)
                if p == 0 and done is not None:
                    feedback.append(done)
            else:
                pred, (alarm, saved, edit) = a.step(x, y)[:2]
                event = None
            err[t - 1] = np.mean((pred - w.target[t - 1]) ** 2)
            width[t - 1] = a.g.width
            if alarm:
                alarms.append(t - 1)
            if alarm or edit:
                act = op = -1
                paid = probe = 0
                if event is not None:
                    act, op, paid, probe = event[:4]
                    if event[6]:
                        eligible += 1
                        opened += int(paid)
                        adopted += int(op >= 5)
                        repairs += int(op == 5)
                        swaps += int(op == 6)
                        if p == 0 and t + HORIZON <= n:
                            tests.append(inspect(a, w, t, event))
                events.append(
                    [p, t, alarm, saved, edit, act, op, paid, probe, a.g.width]
                )
                if p == 0:
                    g = a.g
                    graphs.extend(
                        [
                            t,
                            len(g.keys),
                            len(g.edge),
                            *g.keys,
                            *g.src,
                            *g.edge,
                            *g.w.ravel(),
                        ]
                    )
                    trace.append([t, a.monitor.updates, a.used])
        seg = np.array([err[s : s + 32].mean() for s in w.cuts[:-1]])
        by_segment.append(seg)
        detected = sum(any(s <= q < s + 24 for q in alarms) for s in w.cuts[1:-1])
        updates = delta = 0
        if isinstance(a, Search):
            updates = a.monitor.updates
            delta = np.linalg.norm(a.monitor.w)
        if p == 0:
            end = np.r_[a.monitor.hidden.ravel(), a.monitor.w, a.monitor.inv.ravel()]
        assert np.isfinite(err).all() and a.used <= RATE * n and a.peak <= SPACE
        metrics.append(
            [
                err.mean(),
                seg[22:].mean() if len(seg) > 1 else 0.0,
                a.used,
                n,
                a.skips,
                a.peak,
                len(alarms),
                detected,
                width.mean(),
                width.max(),
                len(a.bank),
                eligible,
                opened,
                adopted,
                repairs,
                swaps,
                updates,
                delta,
            ]
        )
    return dict(
        cuts=w.cuts,
        kinds=w.kinds,
        events=np.asarray(events, dtype=np.int32).reshape(-1, 10),
        graphs=np.array(graphs),
        monitor=end,
        trace=np.asarray(trace, dtype=np.int64).reshape(-1, 3),
        check=np.asarray(tests, dtype=float).reshape(-1, len(CHECK)),
        feedback=np.asarray(feedback).reshape(-1, 3),
        metrics=np.asarray(metrics),
        early=np.asarray(by_segment),
    )


def series(seed, mode, net):
    data = {}
    for i in range(10 if mode == "mixed" else 5):
        row = record(World(seed + 100 + i, mode), net)
        data.update({f"{i}_{key}": v for key, v in row.items()})
    return data
