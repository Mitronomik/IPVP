"""External instrumentation. Full-precision per-life and segment endpoints."""

import numpy as np
from agent17 import GROUPS, ACTIONS, RATE, SPACE, make, Adaptive, D, H
from world17 import Stream

FIELDS = (
    "life",
    "early",
    "alarms",
    "detected",
    "skips",
    "used",
    "peak",
    "max_width",
    "mean_width",
    "shadow_gain",
    "changed",
    "windows",
    "delta_a",
    "delta_v",
    "steps",
    "archive",
)


def record(w, net, groups=GROUPS, factory=make):
    n = len(w.x)
    events = []
    decisions = []
    shadow = []
    weights = []
    endpoints = []
    early = []
    chosen = []
    curves = []
    for p, name in enumerate(groups):
        a = factory(name, net, w.seed)
        adaptive = isinstance(a, Adaptive)
        if adaptive:
            start = a.judge.vector()
        err = np.empty(n)
        width = np.empty(n, int)
        alarms = []
        windows = []
        actions = np.zeros((len(w.laws), len(ACTIONS)), int)
        for t, (x, y) in enumerate(zip(w.x, w.y)):
            if adaptive:
                pred, (alarm, saved, edit), done = a.step(x, y)
                if done is not None:
                    stamp, ids, ix, old, actual = done
                    costs = np.full(len(ACTIONS), -1.0)
                    costs[ids] = actual
                    if p == 0:
                        shadow.append([stamp, ids[ix], ids[old], *costs])
                    if len(w.laws) > 1 and stamp > w.cuts[14]:
                        windows.append((actual[old] - actual[ix], ix != old))
            else:
                pred, (alarm, saved, edit) = a.step(x, y)
            err[t] = np.mean((pred - w.target[t]) ** 2)
            width[t] = a.g.width
            if alarm:
                alarms.append(t)
            if alarm or edit:
                act = old = -1
                if edit and adaptive:
                    z = a.pending
                    act = z["ids"][z["chosen"]]
                    old = z["ids"][z["initial"]]
                    j = np.searchsorted(w.cuts, t, side="right") - 1
                    actions[j, act] += 1
                    if p == 0:
                        decisions.append(
                            [t + 1, *[int(k in z["ids"]) for k in range(5)]]
                        )
                events.append(
                    [
                        p,
                        t + 1,
                        alarm,
                        saved,
                        edit,
                        act,
                        old,
                        a.g.width,
                        sum(bool(k) for k in a.g.src),
                        int(bool(a.g.edge)),
                    ]
                )
                if p == 0:
                    g = a.g
                    weights.extend(
                        [
                            t + 1,
                            len(g.keys),
                            len(g.edge),
                            *g.keys,
                            *g.src,
                            *g.edge,
                            *g.w.ravel(),
                        ]
                    )
        seg = np.array([err[s : s + 32].mean() for s in w.cuts[:-1]])
        early.append(seg)
        curves.append([np.mean(e) for e in np.array_split(err, 32)])
        chosen.append(actions)
        assert np.isfinite(err).all() and a.used <= n * RATE and a.peak <= SPACE
        detected = sum(any(s <= q < s + 24 for q in alarms) for s in w.cuts[1:-1])
        da = dv = 0.0
        if adaptive:
            vec = a.judge.vector()
            delta = vec - start
            da, dv = np.linalg.norm(delta[: D * H]), np.linalg.norm(delta[D * H :])
            if name == "frozen":
                assert da == dv == 0
        if p == 0:
            end = vec
        gain, changed = np.mean(windows, axis=0) if windows else (0.0, 0.0)
        endpoints.append(
            [
                err.mean(),
                seg[14:].mean() if len(seg) > 1 else 0.0,
                len(alarms),
                detected,
                a.skips,
                a.used,
                a.peak,
                width.max(),
                width.mean(),
                gain,
                changed,
                len(windows),
                da,
                dv,
                n,
                len(a.bank),
            ]
        )
    return dict(
        cuts=w.cuts,
        kinds=w.kinds,
        events=np.asarray(events, dtype=np.int32).reshape(-1, 10),
        decisions=np.asarray(decisions, dtype=np.int32).reshape(-1, 6),
        actions=np.array(chosen),
        end=end,
        graphs=np.array(weights),
        feedback=np.asarray(shadow).reshape(-1, 8),
        metrics=np.asarray(endpoints),
        early=np.array(early),
        curve=np.array(curves),
    )


def series(seed, mode, net):
    result = {}
    for i in range(12):
        z = record(Stream(seed + 100 + i, mode), net)
        result.update({f"{i}_{k}": v for k, v in z.items()})
    return result
