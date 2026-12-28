"""Open 03B: cross two frozen controllers, noise and input range on shared seeds."""

import json
from pathlib import Path
import sys
import numpy as np
from experiment import trial, infer, decide, rng
from analyze import score

SCALES = [1.0, 1.45]
NOISE = [0.02, 0.07]


def generate(emit):
    seeds = np.arange(71001, 71065)
    for i, scale in enumerate(SCALES):
        for j, noise in enumerate(NOISE):
            log = trial(seeds, (scale, noise))
            if i == j == 1:
                for key, val in trial(seeds, True).items():
                    if key != "transfer":
                        np.testing.assert_equal(val, log[key])
            for r in [1, 2]:
                with np.load(f"raw/{r}-controller.npz") as state:
                    prob = infer(state, log["features"])
                ask, active = decide(prob)
                log[f"prob{r}"] = prob
                log[f"ask{r}"] = ask
                log[f"active{r}"] = active
            emit(f"B{i}{j}", log)


def estimate(x):
    ix = rng(907).integers(len(x), size=(5000, len(x)))
    lo, hi = np.quantile(x[ix].mean(1), [0.025, 0.975])
    return dict(
        mean=float(x.mean()),
        ci=[float(lo), float(hi)],
        meets=bool(x.mean() >= 0.15 and lo > 0),
    )


def analyze():
    d = {}
    y = np.arange(256) % 4
    errors = np.zeros((2, 2, 2, 64))
    for i in range(2):
        for j in range(2):
            with np.load(f"raw/B{i}{j}.npz") as log:
                for r in (1, 2):
                    a = log[f"active{r}"].argmax(1)
                    e = a[1::4] == 2
                    errors[r - 1, i, j] = e
                    s = score(y, a, log["exam"][:, 1:])
                    s.update(
                        scale=SCALES[i],
                        noise=NOISE[j],
                        queries=int(log[f"ask{r}"].sum()),
                        D_to_S=int(e.sum()),
                    )
                    d[f"{r}B{i}{j}"] = s
                    print(r, i, j, s["matrix"], s["accuracy"][0])
    contrasts = {}
    for r, e in enumerate(errors, 1):
        contrasts[f"noise{r}"] = estimate((e[:, 1] - e[:, 0]).mean(0))
        contrasts[f"range{r}"] = estimate((e[1] - e[0]).mean(0))
    contrasts["controller1_minus_2"] = estimate(errors[0, 1, 1] - errors[1, 1, 1])
    d["contrasts"] = contrasts
    print(contrasts)
    Path("paired_summary.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "--run" in sys.argv:

        def save(panel, log):
            with open(f"raw/{panel}.npz", "xb") as f:
                np.savez_compressed(f, **log)

        generate(save)
    analyze()
