"""IPVP-D Open 05B. Only bought evidence is inserted in each private rolling history."""

from pathlib import Path
import sys
import json
import csv
import numpy as np
from sources import rng, layout, matched, sample, encode
from doubt import ACTIONS, belief, path
from assess import ci

MODES = ("selective", "no_endpoint", "stale", "random", "rule", "full")


def one(seed):
    r = rng(seed)
    order, family = layout(r, "E")
    past = np.vstack([matched(r, 36), matched(r, 12)])
    future = sample(r, 192, 1 / 6, 1 / 6, "E")
    y = r.integers(0, 2, 240, dtype=np.uint8)
    base = np.vstack([past, future])
    alt = base.copy()
    perm = np.array([0, 3, 4, 1, 2, 5])
    alt[96:168] = base[96:168, perm]
    roles = np.tile(family, (192, 1))
    roles[48:120] = np.array([0, 0, 0, 1, 2, -1])[perm[order]]
    random = r.integers(6, 26, 192)
    return encode(base[:, order], y), encode(alt[:, order], y), y, family, roles, random


def environments():
    return dict(
        zip(
            ["stable", "switch", "truth", "family", "roles", "random"],
            map(np.stack, zip(*(one(s) for s in range(135001, 135065)))),
        )
    )


class Ledger:
    def __init__(self, x, y):
        self.err = (x != y[:, :, None]).transpose(0, 2, 1).copy()
        self.dis = (x[:, :, :, None] != x[:, :, None, :]).transpose(0, 2, 3, 1).copy()

    def memory(self):
        def rates(a):
            return np.stack([a[..., :36].mean(-1), a[..., 36:].mean(-1)], -1)

        return rates(self.err), rates(self.dis)

    def update(self, x, y, a, b, mode):
        if mode == "stale":
            return
        idx = np.arange(len(x))
        bought = np.zeros(x.shape, bool)
        bought[:, 0] = True
        bought[idx, a] = True
        bought[idx, b] = True
        if mode == "full":
            bought.fill(True)
        both = bought[:, :, None] & bought[:, None, :]

        def append(history, mask, values):
            selected = history[mask]
            selected[:, :-1] = selected[:, 1:].copy()
            selected[:, -1] = values[mask]
            history[mask] = selected

        if mode != "no_endpoint":
            append(self.err, bought, x != y[:, None])
        append(self.dis, both, x[:, :, None] != x[:, None, :])


def decide(model, mem, current, mode, random):
    if mode == "random":
        a, b = ACTIONS[random].T
    elif mode == "rule":
        m, p = mem
        rates = (3 * m[:, :, 0] + m[:, :, 1]) / 4
        mismatch = (3 * p[:, :, :, 0] + p[:, :, :, 1]) / 4
        joint = (rates[:, None, :] + rates[:, :, None] - mismatch) / 2
        i = np.arange(len(m))
        a = (rates[:, 1:] + joint[:, 0, 1:]).argmin(1) + 1
        score = rates[:, 1:] + joint[:, 0, 1:] + joint[i, a, 1:]
        score[i, a - 1] = np.inf
        b = score.argmin(1) + 1
    else:
        z = path(model, mem, current)
        return z["a"], z["b"], z["p"][:, 2]
    return a, b, belief(model, mem, current, a, b)


def rollout(model, data, world, mode):
    x, y = data[world], data["truth"]
    ledger = Ledger(x[:, :48], y[:, :48])
    aa = []
    bb = []
    post = []
    for j in range(192):
        current = x[:, 48 + j]
        a, b, p = decide(model, ledger.memory(), current, mode, data["random"][:, j])
        aa.append(a)
        bb.append(b)
        post.append(p)
        outcome = None if mode == "no_endpoint" else y[:, 48 + j]
        ledger.update(current, outcome, a, b, mode)
    return (
        np.stack(aa, 1).astype("uint8"),
        np.stack(bb, 1).astype("uint8"),
        np.stack(post, 1),
    )


def run(emit):
    data = environments()
    emit("stream", data)
    for rep in [1, 2]:
        with np.load(f"raw/{rep}-model.npz") as f:
            model = dict(f)
        for world in ("switch", "stable"):
            log = {}
            for mode in MODES:
                a, b, p = rollout(model, data, world, mode)
                assert np.all((a != b) & (a > 0) & (b > 0))
                log[mode + "_a"] = a
                log[mode + "_b"] = b
                log[mode + "_p"] = p
            emit(f"{rep}-{world}", log)


def measures(data, world, log, mode):
    a, b, p = [log[mode + "_" + s] for s in "abp"]
    roles = (
        data["roles"]
        if world == "switch"
        else np.broadcast_to(data["family"][:, None, :], (64, 192, 6))
    )

    def family(x):
        return np.take_along_axis(roles, x[:, :, None], 2)[:, :, 0]

    f, g = family(a), family(b)
    ok = data[world][:, 48:, 0] == data["truth"][:, 48:]
    return {
        "independent": (f > 0) & (g > 0) & (f != g),
        "loss": (p - ok) ** 2,
        "accuracy": (p >= 0.5) == ok,
        "wrong": ~ok,
        "revised": p < 0.5,
    }


def report():
    summary = {}
    rows = []
    with np.load("raw/stream.npz") as f:
        data = dict(f)
    for rep in ("1", "2"):
        for world in ("switch", "stable"):
            with np.load(f"raw/{rep}-{world}.npz") as f:
                log = dict(f)
            s = {}
            for mode in MODES:
                metrics = measures(data, world, log, mode)
                periods = {}
                for start in range(0, 192, 24):
                    k = {m: vals[:, start : start + 24] for m, vals in metrics.items()}
                    q = {m: ci(k[m]) for m in ("independent", "loss", "accuracy")}
                    q.update(
                        recovery=ci(k["revised"], k["wrong"]),
                        damage=ci(k["revised"], ~k["wrong"]),
                    )
                    periods[start] = q
                    rows.append(
                        dict(
                            rep=rep,
                            world=world,
                            mode=mode,
                            start=start,
                            end=start + 23,
                            **{m: v[0] for m, v in q.items()},
                        )
                    )
                s[mode] = periods
            summary[rep + world] = s
        live = summary[rep + "switch"]
        static = summary[rep + "stable"]
        for m in ("selective", "no_endpoint"):
            after = live[m][96]
            back = live[m][168]
            stable = np.mean([static[m][i]["independent"][0] for i in [96, 168]])
            gain = 1 - after["loss"][0] / live["stale"][96]["loss"][0]
            tests = dict(
                after=after["independent"][0] >= 0.7,
                back=back["independent"][0] >= 0.7,
                stable=bool(stable >= 0.8),
                brier=gain >= 0.15,
            )
            summary[rep + m] = dict(
                stable=float(stable),
                gain=gain,
                checks=tests,
                passed=all(tests.values()),
            )
            print(rep, m, summary[rep + m])
    with open("trajectory.csv", "w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    Path("stream_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "--run" in sys.argv:

        def save(key, log):
            with open("raw/" + key + ".npz", "xb") as f:
                np.savez_compressed(f, **log)

        run(save)
    report()
