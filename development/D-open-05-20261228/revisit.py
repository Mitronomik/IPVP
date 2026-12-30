"""IPVP-D Open 05C. External exploration and recency controls on fresh paired streams."""

import sys
import json
from pathlib import Path
import numpy as np
from stream import Ledger, one, measures
from doubt import path, belief
from assess import ci

ARMS = ["base", "R", "S", "RS"]


def fresh():
    return dict(
        zip(
            ["stable", "switch", "truth", "family", "roles", "random"],
            map(np.stack, zip(*(one(s) for s in range(145001, 145065)))),
        )
    )


def short(ledger):
    def rate(x):
        return np.stack([x[..., -16:-4].mean(-1), x[..., -4:].mean(-1)], -1)

    return rate(ledger.err), rate(ledger.dis)


def rollout(model, data, world, arm):
    x, y = data[world], data["truth"]
    ledger = Ledger(x[:, :48], y[:, :48])
    aa = []
    bb = []
    post = []
    last = np.full((64, 6), -1)
    idx = np.arange(64)
    for t in range(192):
        mem = short(ledger) if "S" in arm else ledger.memory()
        current = x[:, 48 + t]
        z = path(model, mem, current)
        a, b = z["a"], z["b"]
        if "R" in arm and (t + 1) % 5 == 0:
            when = last.copy()
            when[idx, a] = t
            b = 1 + when[:, 1:].argmin(1)
        assert np.all(a != b)
        p = belief(model, mem, current, a, b)
        aa.append(a)
        bb.append(b)
        post.append(p)
        ledger.update(current, y[:, 48 + t], a, b, "selective")
        last[idx, a] = t
        last[idx, b] = t
    return (
        np.stack(aa, 1).astype("uint8"),
        np.stack(bb, 1).astype("uint8"),
        np.stack(post, 1),
    )


def run(emit):
    data = fresh()
    emit("C-stream", data)
    for rep in [1, 2]:
        with np.load(f"raw/{rep}-model.npz") as f:
            model = dict(f)
        for world in ("switch", "stable"):
            log = {}
            for arm in ARMS:
                for k, v in zip("abp", rollout(model, data, world, arm)):
                    log[arm + "_" + k] = v
            emit(f"C{rep}-{world}", log)


def missed(data, log, mode):
    a = log[mode + "_a"][:, 48:120]
    b = log[mode + "_b"][:, 48:120]
    targets = data["roles"][:, 48, :] > 0
    count = (
        ((a[:, :, None] == np.arange(6)) | (b[:, :, None] == np.arange(6)))
        .sum(1)[targets]
        .reshape(-1, 2)
    )
    useful = measures(data, "switch", log, mode)["independent"][:, 48:120]
    return dict(
        any_unvisited=int(np.sum(count.min(1) == 0)),
        neither_visited=int(np.sum(count.max(1) == 0)),
        never_pair=int(np.sum(~useful.any(1))),
        median_min=float(np.median(count.min(1))),
    )


def report():
    result = {}
    with np.load("raw/C-stream.npz") as f:
        data = dict(f)
    for rep in ["1", "2"]:
        with np.load("raw/stream.npz") as prior, np.load(
            "raw/" + rep + "-switch.npz"
        ) as log:
            result["posthoc_B" + rep] = missed(prior, log, "selective")
        store = {}
        for world in ("switch", "stable"):
            with np.load(f"raw/C{rep}-{world}.npz") as f:
                log = dict(f)
            outcomes = {arm: measures(data, world, log, arm) for arm in ARMS}
            for start in [96, 168]:
                period = {}
                for arm, v in outcomes.items():
                    s = np.arange(start, start + 24)
                    regular = s[(s + 1) % 5 != 0]
                    q = {}
                    for metric in ["independent", "loss", "accuracy"]:
                        x = v[metric][:, s].astype(float)
                        baseline = outcomes["base"][metric][:, s].astype(float)
                        q[metric] = ci(x)
                        q["delta_" + metric] = ci(x - baseline)
                        q["regular_" + metric] = ci(v[metric][:, regular])
                    if start == 96 and world == "switch":
                        q["missed"] = missed(data, log, arm)
                    period[arm] = q
                store[world + str(start)] = period
        for arm in ARMS[1:]:
            m = store["switch96"]
            stable = store["stable96"]
            gain = 1 - m[arm]["loss"][0] / m["base"]["loss"][0]
            adverse = stable[arm]["loss"][0] / stable["base"]["loss"][0] - 1
            delta = m[arm]["delta_independent"][0]
            store[arm] = dict(
                gain=gain,
                adverse=adverse,
                delta=delta,
                passed=delta >= 0.15 and gain >= 0.05 and adverse <= 0.05,
            )
            print(rep, arm, store[arm])
        for a, q in store["switch96"].items():
            print(
                rep,
                a,
                q["independent"][0],
                q["loss"][0],
                q["regular_independent"][0],
                q["missed"],
            )
        result[rep] = store
    Path("revisit_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "--run" in sys.argv:

        def save(key, log):
            with open("raw/" + key + ".npz", "xb") as f:
                np.savez_compressed(f, **log)

        run(save)
    report()
