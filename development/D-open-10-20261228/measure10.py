"""Prespecified estimates. All counterfactual MSE and gap labels stay outside the agents."""

from pathlib import Path
import json
import csv
import numpy as np
from active10 import POLICIES
from lab10 import SEEDS, MODES, PRICE, rng, take
from life10 import KEYS, KINDS, MODES as GROUPS


def ci(d, idx):
    return [float(d.mean()), *np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist()]


def means(row):
    return {k: float(v.mean()) for k, v in row.items()}


def acquisition(z, seed):
    rows = {}
    n = len(z["seeds"])
    idx = rng(seed, 106).integers(n, size=(5000, n))
    for mode in MODES:

        def pull(key):
            return z[mode + "_" + key]

        cnt = pull("count").astype(int)
        losses = pull("loss")
        actions = pull("actions")
        priority = pull("value")[:, 0]
        labels = pull("labels")
        missing = pull("missing")
        first = take(labels, actions[0, :, 0])
        second = take(labels, actions[0, :, 1])
        selected = take(losses[0], cnt)
        row = dict(
            request=(cnt > 0),
            count=cnt,
            score=priority,
            passive=losses[0, :, 0],
            learned=selected,
            paid=selected + PRICE * cnt,
            first_right=take(missing, first),
            both=take(missing, first) & take(missing, second) & (first != second),
            first_gain=pull("first").mean(1) - losses[0, :, 1],
            response_sensitive=(pull("changed") != actions[0, :, 1]),
            voluntary_pair=(cnt >= 2)
            & take(missing, first)
            & take(missing, second)
            & (first != second),
            oracle=pull("first").min(1),
        )
        for k, name in enumerate(POLICIES):
            row[name + "_1"] = losses[k, :, 1]
            row[name + "_2"] = losses[k, :, 2]
            row[name + "_matched"] = take(losses[k], cnt)
        rows[mode] = row
    a = rows["gap"]["score"]
    b = rows["full"]["score"]
    matrix = (a[:, None] > b).astype(float) + 0.5 * (a[:, None] == b)
    auc = float(matrix.mean())
    # Pairs are kept together; labels are never supplied to the action policy.
    single = {
        k: 0.5 * (rows["gap"][k].astype(float) + rows["twin"][k].astype(float))
        for k in rows["gap"]
    }
    joint = rows["gap"]["first_right"] & rows["twin"]["first_right"]
    d = rows["double"]
    u = rows["full"]
    mix = {
        k: (u[k] + single[k] + d[k]) / 3
        for k in (
            "passive",
            "paid",
            "random_2",
            "learned",
            "leverage_matched",
            "count",
            "far_matched",
            "shuffled_matched",
        )
    }
    contrasts = dict(
        first=ci(single["first_gain"], idx),
        random2=ci(d["random_2"] - d["learned_2"], idx),
        frozen2=ci(d["frozen_2"] - d["learned_2"], idx),
        leverage2=ci(d["leverage_2"] - d["learned_2"], idx),
        vs_passive=ci(mix["passive"] - mix["paid"], idx),
        vs_random=ci(mix["random_2"] + 2 * PRICE - mix["paid"], idx),
        full_cost=ci(u["paid"] - u["passive"], idx),
    )
    for name in ("far", "leverage", "shuffled"):
        contrasts[name + "_matched"] = ci(mix[name + "_matched"] - mix["learned"], idx)

    def gain(k, lim):
        val, low, _ = contrasts[k]
        return val >= lim and low > 0

    passed = dict(
        detect=auc >= 0.85
        and single["request"].mean() >= 0.8
        and u["request"].mean() <= 0.25,
        choose=single["first_right"].mean() >= 0.75
        and joint.mean() >= 0.6
        and gain("first", 0.02),
        sequence=d["both"].mean() >= 0.65
        and gain("random2", 0.025)
        and gain("frozen2", 0.015),
        net=gain("vs_passive", 0.02)
        and gain("vs_random", 0.02)
        and contrasts["full_cost"][0] <= 0.005,
    )
    return dict(
        auc=auc,
        joint=float(joint.mean()),
        single=means(single),
        mixture=means(mix),
        means={k: means(r) for k, r in rows.items()},
        contrasts=contrasts,
        criteria={k: bool(v) for k, v in passed.items()},
        all_pass=bool(all(passed.values())),
    )


def integration(z, seed):
    idx = rng(seed, 107).integers(16, size=(5000, 16))
    result = {}
    for j, kind in enumerate(KINDS):
        rows = z["rows"][:, j]
        end = rows[:, -4:, :, KEYS.index("exam")].mean(1)
        contrasts = {
            name: ci(end[:, m] - end[:, 0], idx) for m, name in enumerate(GROUPS) if m
        }
        groups = {}
        for m, name in enumerate(GROUPS):

            def col(k):
                return rows[:, :, m, KEYS.index(k)]

            groups[name] = dict(
                last_mse=float(end[:, m].mean()),
                avg_mse=float(col("exam").mean()),
                cost=float(col("cost").sum(1).mean()),
                mean_size=float(col("after").mean()),
                max_size=int(col("after").max()),
                end_size=float(col("after")[:, -1].mean()),
                end_params=float(col("params")[:, -1].mean()),
                end_memory=float(col("memory")[:, -1].mean()),
                proposals=int((col("proposal") != 0).sum()),
                growth=int((col("after") > col("before")).sum()),
                useful=int(col("useful").sum()),
                trims=int((col("after") < col("before")).sum()),
                queries=int(col("queries").sum()),
                changed_lives=int((col("after") != col("before")).any(1).sum()),
            )
        result[kind] = dict(
            groups=groups,
            contrasts=contrasts,
            beats_all=bool(all(v[1] > 0 for v in contrasts.values())),
        )
    return result


def write(folder):
    folder.mkdir(exist_ok=True)
    records = {}
    with (folder / "contrasts.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["seed", "panel", "effect", "mean", "low", "high"])
        for seed in SEEDS:
            with np.load(f"raw/{seed}.npz") as archive:
                a = acquisition(dict(archive), seed)
            with np.load(f"life/{seed}.npz") as archive:
                b = integration(dict(archive), seed)
            records[seed] = dict(active=a, life=b)
            for name, panel in [("active", a), *b.items()]:
                for field, values in panel["contrasts"].items():
                    out.writerow([seed, name, field, *values])
    (folder / "summary.json").write_text(
        json.dumps(records, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    write(Path("derived"))
