"""Unmarked stream experiments. The independent evaluator checks all structural edits."""

import numpy as np
from agent15 import Stream, POLICIES, fit, predict, loss, rng
from world15 import segment, law


def edit_test(agent, old, seed, t, d, shift):
    data = np.asarray(agent.buf)
    x, y = data[:, :4], data[:, 4:]
    test = rng(seed, 176, t).uniform(-1, 1, (128, 4))
    target = law(seed, d, test, shift)
    return [
        loss(predict(test, old, fit(x, y, old)), target),
        loss(predict(test, agent.keys, agent.c), target),
    ]


def run(seed, mode, net, policies=POLICIES, factory=Stream, orders=None):
    x, y, target, cuts, orders = segment(seed, mode, orders)
    labels = np.repeat(orders, np.diff(cuts))
    n = len(x)
    err = np.empty((len(policies), n))
    width = np.empty_like(err, dtype=np.int16)
    events = []
    edits = []
    end = []
    weights = []
    for i, p in enumerate(policies):
        a = factory(p, net)
        for t, (u, v) in enumerate(zip(x, y)):
            pred, report = a.step(u, v)
            err[i, t] = np.mean((pred - target[t]) ** 2)
            width[i, t] = len(a.keys)
            if report["alarm"] or report["recall"] >= 0:
                events.append(
                    [
                        i,
                        t,
                        int(report["alarm"]),
                        report["save"],
                        report["source"] - 1,
                        report["recall"],
                    ]
                )
            if report["old"] is not None:
                before, after = edit_test(
                    a, report["old"], seed, t, int(labels[t]), mode == "shift"
                )
                key = next(iter(set(report["old"]) ^ set(a.keys)))
                edits.append([i, t, report["action"], key, before, after])
            if i == 0 and (a.anchor == a.t or t == n - 1):
                weights.extend([t, len(a.keys), *a.keys, *a.c.ravel()])
        end.append([a.used, a.skipped, a.peak, a.storage(), len(a.archive)])
    return dict(
        cuts=cuts,
        orders=orders,
        err=err,
        width=width,
        events=np.array(events, dtype=np.int32).reshape(-1, 6),
        edits=np.array(edits).reshape(-1, 6),
        end=np.array(end),
        weights=np.array(weights),
    )


def series(seed, mode, net):
    archive = {}
    for i in range(10):
        for k, v in run(seed + 4000 + i, mode, net).items():
            archive[f"{i}_{k}"] = v
    return archive
