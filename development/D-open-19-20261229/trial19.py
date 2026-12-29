"""Recorder. Independent ablations on fresh commands cannot affect future decisions."""

import json
import numpy as np
from agent19 import GROUPS, OPS, Builder, Chain, RATE, SPACE, rng, bindings, solve, make
from world19 import World, mean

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
    "programs",
    "uses",
    "created",
    "refined",
    "max_depth",
    "updates",
)
EXAM = (
    "section",
    "t",
    "compound",
    "called",
    "prior",
    "rebound",
    "exact",
    "mse",
    "single",
    "deleted",
    "strict",
)


def ablate(w, j, g, window, birth):
    word, axis, _, _ = w.rules[j]
    start = w.cuts[j]
    if not isinstance(g, Chain):
        return [j, start + 32, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    test = rng(w.seed, 414, j).uniform(-1, 1, (256, 4))
    target = mean(test, *w.rules[j])
    e = float(np.mean((g.predict(test) - target) ** 2))
    seq = g.word
    if len(seq) == 1 or window is None:
        return [j, start + 32, 0, 0, 0, 0, 0, e, 0, 0, 0]
    x, y = window[:, :4], window[:, 4:]

    def alternative(codes):
        h = np.stack([bindings(x, v) for v in codes])
        z = np.stack([bindings(test, v) for v in codes])
        return float(np.mean((z @ solve(h, y) - target) ** 2, axis=(2, 3)).min())

    basic = alternative(OPS)
    deletion = alternative([seq[:i] + seq[i + 1 :] for i in range(len(seq))])
    prior = g.reused and seq in birth and birth[seq][0] <= start
    rebound = prior and birth[seq][1] != g.axis
    strict = rebound and min(basic, deletion) - e >= 0.02
    return [
        j,
        start + 32,
        1,
        g.reused,
        prior,
        rebound,
        seq == word and axis == g.axis,
        e,
        basic,
        deletion,
        strict,
    ]


def pack(obj):
    return np.frombuffer(
        json.dumps(obj, separators=(",", ":"), allow_nan=False).encode(), dtype=np.uint8
    )


def record(w, agents):
    n = len(w.x)
    metrics = []
    exams = []
    events = []
    decisions = []
    feedback = []
    first = []
    log = []
    registry = {}
    trials = []
    cuts = {int(t) + 32: j for j, t in enumerate(w.cuts[:-1])}
    for p, a in enumerate(agents):
        err = np.empty(n)
        width = np.empty(n, int)
        alarms = []
        birth = {}
        uses = refined = depth = 0
        window = None
        builder = isinstance(a, Builder)
        for t, (x, y) in enumerate(zip(w.x, w.y), 1):
            row = a.step(x, y)
            pred, (alarm, saved, edit) = row[:2]
            err[t - 1] = np.mean((pred - w.target[t - 1]) ** 2)
            width[t - 1] = a.g.width
            if alarm:
                alarms.append(t - 1)
                window = None
            if builder:
                _, _, ev, done = row
                if done is not None:
                    when, word, ax, gain, added = done
                    if added:
                        birth[word] = (t, ax)
                    if p == 0:
                        feedback.append([t, when, word, ax, gain, added])
                if ev:
                    word, ax, origin, opts, scores = ev
                    depth = max(depth, len(word))
                    uses += int(origin == "stored")
                    refined += int(origin in ("extend", "splice", "mutate", "delete"))
                    if p == 0:
                        window = np.asarray(a.buf)
                        decisions.append([t, word, ax, origin, opts])
                        trials.append(
                            [t, min(scores[k][0] for k in OPS), scores[word][0]]
                        )
            if alarm or edit:
                events.append([p, t, alarm, edit, a.g.width])
                if p == 0:
                    log.append([t, a.g.dump()])
            if p == 0 and t in cuts:
                exams.append(ablate(w, cuts[t], a.g, window, birth))
        early = np.array([err[s : s + 32].mean() for s in w.cuts[:-1]])
        first.append(early)
        hits = sum(any(s <= q < s + 24 for q in alarms) for s in w.cuts[1:-1])
        assert a.used <= RATE * n and a.peak <= SPACE and np.isfinite(err).all()
        metrics.append(
            [
                err.mean(),
                early[-8:].mean(),
                a.used,
                n,
                a.skips,
                a.peak,
                len(alarms),
                hits,
                width.mean(),
                width.max(),
                len(a.book) if builder else 0,
                uses,
                len(birth),
                refined,
                depth,
                a.monitor.updates if builder else 0,
            ]
        )
        if builder:
            registry[p] = [a.rank(), a.book, a.fixed]
        if p == 0:
            end = np.r_[a.monitor.hidden.ravel(), a.monitor.w, a.monitor.inv.ravel()]
    return dict(
        cuts=w.cuts,
        early=np.asarray(first),
        metrics=np.asarray(metrics),
        exam=np.asarray(exams, dtype=float),
        events=np.asarray(events, dtype=np.int32),
        graphs=pack(log),
        decisions=pack(decisions),
        feedback=pack(feedback),
        bank=pack(registry),
        monitor=end,
        trials=np.array(trials),
    )


def series(seed, mode, net):
    data = {}
    for i in range(10 if mode == "mixed" else 5):
        w = World(seed + 100 + i, mode)
        z = record(w, [make(name, net, w.seed) for name in GROUPS])
        data.update({f"{i}_{key}": v for key, v in z.items()})
    return data
