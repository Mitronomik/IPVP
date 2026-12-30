"""Recompute all metrics from raw trials, clustered on paired base worlds."""

from pathlib import Path
import json
import numpy as np
from agent11 import ACTIONS, PRICE, rng
from world11 import SEEDS, POLS, MODES, MATCHED


def frac(x):
    return float(np.mean(x)) if x.size else None


def analyze(z, seed):
    full = z["path"]
    result = {}
    idx = rng(seed, 117).integers(len(full), size=(5000, len(full)))
    for mode, s in [("primary", slice(0, 5)), ("transfer", slice(5, 8))] + [
        (m, slice(i, i + 1)) for i, m in enumerate(MODES)
    ]:
        path = full[:, s]
        a = path[:, :, :, :, 0].astype(int)
        cost = PRICE[a].cumsum(-1)
        mse = path[..., 2]
        total = mse + cost
        candidates = z["mse"][:, s]
        first = candidates[:, :, 0, :] + PRICE
        np.testing.assert_array_equal(first, total[:, :, 1:5, 0])
        pick = a[:, :, 0, 0]
        best = first.argmin(-1)
        margin = np.diff(np.sort(first, axis=-1), axis=-1)[..., 0]
        chosen = a[:, :, 0]
        growth = chosen == 3
        useful = candidates[..., 3] <= 0.98 * candidates[..., 2]
        stats = dict(
            n=pick.size,
            first_counts=np.bincount(pick.ravel(), minlength=4).tolist(),
            best_counts=np.bincount(best.ravel(), minlength=4).tolist(),
            accuracy=frac(best == pick),
            oracle=frac(first.min(-1)),
            regret=frac(total[:, :, 0, 0] - first.min(-1)),
            recall={},
            policies={},
            first_growth=[
                int((growth[..., 0] & useful[..., 0]).sum()),
                int(growth[..., 0].sum()),
            ],
            all_growth=[int((growth & useful).sum()), int(growth.sum())],
            actions=[int((chosen == k).sum()) for k in (1, 2, 3)],
            matched={
                name: path_stats.tolist()
                for name, path_stats in zip(MATCHED, z["matched"][:, s].mean((0, 1)))
            },
        )
        for i, k in enumerate(ACTIONS):
            sel = (best == i) & (margin >= 0.005)
            stats["recall"][k] = [
                int((pick[sel] == i).sum()),
                int(sel.sum()),
                frac(pick[sel] == i),
            ]
        for i, k in enumerate(POLS):
            d = (total[:, :, i, 0] - total[:, :, 0, 0]).mean(1)
            ci = np.quantile(d[idx].mean(1), [0.025, 0.975])
            stats["policies"][k] = dict(
                mse=mse[:, :, i].mean((0, 1)).tolist(),
                J=total[:, :, i].mean((0, 1)).tolist(),
                cost=cost[:, :, i].mean((0, 1)).tolist(),
                width=frac(path[:, :, i, -1, 3]),
                delta=[float(d.mean()), *ci.tolist()],
            )
        result[mode] = stats
    main = result["primary"]
    p = main["policies"]
    check = dict(
        recall=all(
            main["recall"][k][1] >= 20 and main["recall"][k][2] >= 0.65
            for k in ACTIONS[1:]
        ),
        stable=result["stable"]["first_counts"][0] >= 0.9 * result["stable"]["n"],
        noise=result["noise"]["first_counts"][0] >= 0.9 * result["noise"]["n"],
        gain=all(
            p["learned"]["J"][0] <= 0.9 * p[k]["J"][0] and p[k]["delta"][1] > 0
            for k in POLS[1:6]
        ),
        heuristic=p["rule"]["delta"][1] > 0,
    )
    result["support"] = all(check[k] for k in ("recall", "stable", "noise", "gain"))
    result["superiority"] = result["support"] and check["heuristic"]
    result["checks"] = check
    return result


def report():
    data = {}
    for seed in SEEDS:
        with np.load(f"raw/trial{seed}.npz") as f:
            data[seed] = {k: f[k] for k in f.files}
    reports = {str(s): analyze(data[s], s) for s in SEEDS}
    reports["pooled"] = analyze(
        {k: np.concatenate([z[k] for z in data.values()]) for k in data[SEEDS[0]]}, 111
    )
    for k in ("support", "superiority", "checks"):
        del reports["pooled"][k]
    return json.dumps(reports, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    Path("summary.json").write_text(report())
