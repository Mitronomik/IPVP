"""Exploratory controls after inspecting the primary results. No refit."""

import json
from pathlib import Path
import numpy as np
from agent29 import JOBS, N, BUDGET, UNIT, PATHS, Controller, bellman, unrelated, rng
from memory29 import rebuild
from measure29 import per
from audit26 import table, write


def simple(w, trust, price):
    return np.where(
        (w[:, 2] == 0) & (price[:, 0] == np.argmax(trust)), 0.5 * w[:, 3], 0.0
    )


def run(seed, z):
    w, g, p = rebuild(z)
    v = bellman(g, p)
    simple_v = bellman(simple(z["traindata"], z["trust"], z["trainoffers"]), p)
    events = np.zeros((len(PATHS), N, 2, 3), int)
    for r, data in enumerate(z["data"]):
        controller = Controller(w, v, z["trust"], "myopic")
        used = 0
        left = BUDGET
        merits = simple(data, z["trust"], z["offers"])
        for t, rec in enumerate(data):
            o = z["offers"][t]
            price = int(o[1])

            def query():
                return (
                    rec[4:6] if o[0] == z["channels"][r, t] else unrelated(z["bank"], o)
                )

            controller.left = 12 + 108 * t // (N - 1) - used
            paid, ans, *_ = controller.choose(
                rec[:2], rec[2], rec[3], o[0], price, query
            )
            used += paid * price
            events[r, t, 0] = paid, ans, BUDGET - used
            controller.observe(rec[6:8])
            row = simple_v[N - t - 1]
            ask = (
                price <= left
                and merits[t] > UNIT * price + row[left] - row[left - price]
            )
            if ask:
                left -= price
                pair = query()
            else:
                pair = rec[:2]
            events[r, t, 1] = int(ask), int(pair[1] < pair[0]), left
    assert (events[:, :, :, 2] >= 0).all()
    costs = events[:, :, :, 0] * z["offers"][None, :, 1, None] * UNIT
    J = (
        np.take_along_axis(z["data"][:, :, 8:], events[:, :, :, 1], axis=2) + costs
    ).mean(1)
    twins = z["twins"]
    use = (twins[:, 0, 8] >= 0.02) & (twins[:, 0, 1] < twins[:, 0, 0])
    x = twins[use]
    exact = (
        0.5 * ((x[:, 0, 2] != 0) & (x[:, 0, 0] > x[:, 0, 1])).mean()
        + 0.5 * (x[:, 1:, 2] == 0).mean()
    )
    s = z["events"][3, -64:, 0, 0]
    active = z["offers"][-64:, 0] == z["channels"][3, -64:]
    metrics = per(z)
    row = dict(
        seed=seed,
        eligible=use.sum(),
        tie_rule=exact,
        post=int(s.sum()),
        post_right=int(s[active].sum()),
        S_left=int(z["events"][3, -65, 0, 2]),
        S_end=int(z["events"][3, -1, 0, 2]),
        plan=metrics["primary"][0],
        linear=J[:3, 0].mean(),
        simple=J[:3, 1].mean(),
        **{
            f"{name}_{label}": J[i, j]
            for i, name in enumerate(PATHS)
            for j, label in enumerate(("linear", "simple"))
        },
    )
    return row, np.packbits(events[:, :, :, :2]).tolist()


def main():
    rows = []
    bits = {}
    for seed in JOBS:
        with np.load(Path("raw") / f"life{seed}.npz") as archive:
            row, bits[str(seed)] = run(seed, dict(archive))
            rows.append(row)
    table("extra.csv", rows)
    write("extra.json", json.dumps(bits) + "\n")
    m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out = {k: float(v.mean()) for k, v in m.items() if k != "seed"}
    idx = rng(29, 296).integers(30, size=(5000, 30))
    for k in ("linear", "simple"):
        d = m[k] - m["plan"]
        out["vs_" + k] = dict(
            plan_wins=int((d > 0).sum()),
            difference=float(d.mean()),
            ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
        )
    out.update(
        total=int(m["eligible"].sum()),
        checks=int(m["post"].sum()),
        right=int(m["post_right"].sum()),
        no_purchase=int((m["post"] == 0).sum()),
        nonempty_but_idle=int(((m["post"] == 0) & (m["S_left"] > 0)).sum()),
    )
    write("diagnostics.json", json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
