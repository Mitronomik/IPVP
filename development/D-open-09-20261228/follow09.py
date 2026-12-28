"""Prespecified follow-up, after Open 09. The only intervention is training exposure."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scope09 import FITS, N, base, panel, rng, stream, live
from trial09 import steps, experiment
from gate09 import Evidence, fit
from score09 import analyze, measure


def replace(z):
    x = z["x"].copy()
    for i, (held, attr, s) in enumerate(zip(z["held"], z["attr"], z["s"])):
        mapping = np.arange(16)
        vals = attr[:, 0] * 2 + attr[:, 1]
        for j in range(4):
            mapping[(vals == j) & ~held] = np.flatnonzero((vals == j) & held)
        x[i, s + 24 : s + 48] = mapping[x[i, s + 24 : s + 48]]
        assert np.all(held[x[i, s + 24 : s + 48]])
        np.testing.assert_array_equal(attr[x[i]], attr[z["x"][i]])
        np.testing.assert_array_equal(x[i, : s + 24], z["x"][i, : s + 24])
    return dict(z, x=x)


def train_b(seed, model, original):
    z0 = panel(range(seed + 1, seed + 513))
    z = replace(z0)
    route = rng(seed, 91).integers(6, size=512, dtype=np.int8)
    np.testing.assert_equal(route, original["train_route"])
    np.testing.assert_equal(z0["x"], original["train_x"])
    np.testing.assert_equal(stream(z0, route)[1], original["train_y"])
    y = stream(z, route)[1]
    now, _, actions = live(model, z["x"], y, z["attr"])
    e = Evidence(z["x"], y, z["attr"], now)
    i, t = steps(z)
    state = fit(seed, e.features(i, t, z["x"][i, t])[0], e.delta[i, t])
    # Store only modified positions. The remaining training data are in the first archive.
    where = np.arange(len(route))[:, None], z["s"][:, None] + 24 + np.arange(24)
    return state, dict(
        replace_x=z["x"][where], replace_y=y[where], replace_actions=actions[where]
    )


def intervention(control, new, seed):
    n = len(control["auc"])
    index = rng(seed, 93).integers(n, size=(5000, n))
    changes = {}
    for field in ("preserved", "select", "affected"):
        name = "domain.24." + field
        d = control[name] - new[name]
        changes[field] = [
            float(d.mean()),
            *np.quantile(d[index].mean(1), [0.025, 0.975]).tolist(),
        ]

    def gain(f, limit):
        return changes[f][0] >= limit and changes[f][1] > 0

    changes["passes"] = bool(
        gain("preserved", 0.25)
        and gain("select", 0.05)
        and changes["affected"][0] <= 0.05
    )
    return changes


def run(seed):
    with np.load(f"raw/{seed}.npz") as f:
        control = dict(f)
    model = base(seed)
    state, history = train_b(seed, model, control)
    seeds = np.arange(seed + 3000, seed + 3000 + N)
    z = panel(seeds)
    archive = dict(
        **state, **history, seeds=seeds, x=z["x"], noise=z["noise"], s=z["s"]
    )
    report = {}
    for stress, key in enumerate(("main", "stress")):
        rows = {}
        for label, params in (("original", control), ("exposure", state)):
            data = experiment(z, model, params, stress)
            # Outcomes and base tables are deterministic, shared by both arms.
            if label == "original":
                shared = data
                archive[key + "_actions"] = data["actions"]
            else:
                for k in ("actions", "old", "recent", "current"):
                    np.testing.assert_equal(shared[k], data[k])
            prefix = key + "_" + label
            for k in ("keepout", "online"):
                archive[prefix + "_" + k] = data[k]
            archive[prefix + "_domain_delta"] = data["advantage"][0]
            vals = {key + "_" + k: v for k, v in data.items()}
            rows[label] = measure(dict(z, **vals), key)
            report[prefix] = analyze(rows[label], seed)
            for k in (
                "auc",
                "domain.24.affected",
                "domain.24.preserved",
                "domain.24.select",
                "return.48.affected",
                "blind.boundary",
            ):
                archive[prefix + "_" + k] = rows[label][k]
        report[key + "_effect"] = intervention(rows["original"], rows["exposure"], seed)
    return archive, report


def summary(folder, reports):
    (folder / "summary.json").write_text(
        json.dumps(reports, allow_nan=False, separators=(",", ":")) + "\n"
    )
    with (folder / "effects.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["training", "condition", "original_minus_exposure", "mean", "low", "high"]
        )
        for seed, study in reports.items():
            for key in ("main", "stress"):
                for k, v in study[key + "_effect"].items():
                    if k != "passes":
                        out.writerow([seed, key, k, *v])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False)
    reports = {}
    for seed in FITS:
        archive, reports[seed] = run(seed)
        target = folder / f"{seed}.npz"
        np.savez_compressed(target, **archive)
        print(target, target.stat().st_size, flush=True)
    summary(folder, reports)
