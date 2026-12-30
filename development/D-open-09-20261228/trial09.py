"""Run from the study directory. Raw outputs only. No test-set selection."""

import argparse
from pathlib import Path
import numpy as np
from scope09 import FITS, BRANCH, N, TIMES, START, rng, base, panel, stream, live
from gate09 import Evidence, fit, forecast


def steps(z):
    i, t = np.nonzero(np.arange(z["x"].shape[1]) < z["s"][:, None] + 48)
    valid = t >= START
    return i[valid], t[valid]


def train(seed, model):
    z = panel(range(seed + 1, seed + 513))
    route = rng(seed, 91).integers(6, size=512, dtype=np.int8)
    _, y = stream(z, route)
    now, _, actions = live(model, z["x"], y, z["attr"])
    e = Evidence(z["x"], y, z["attr"], now)
    i, t = steps(z)
    f = e.features(i, t, z["x"][i, t])[0]
    state = fit(seed, f, e.delta[i, t])
    return state, dict(
        train_route=route,
        train_x=z["x"],
        train_y=y,
        train_attr=z["attr"],
        train_actions=actions,
    )


def assess(z, model, state, route, stress):
    # All measured forecasts are causal, with the same observation tape for every policy.
    truth, y = stream(z, route, stress)
    x = z["x"]
    n = len(x)
    now, refs, actions = live(model, x, y, z["attr"], z["s"])
    e = Evidence(x, y, z["attr"], now)
    i, t = steps(z)
    v, d, q = forecast(state, e.features(i, t, x[i, t]), now[i, t])
    lag = t - z["s"][i]
    errors = ((v - truth[i, t]) * 0.5) ** 2
    phases = []
    for keep in (lag < 0, lag >= 0, lag < 48):
        total = np.bincount(i[keep], minlength=n)
        phases.append(
            [np.bincount(i[keep], weights=a[keep], minlength=n) / total for a in errors]
        )
    ledgers = []
    for j, k in enumerate(TIMES):
        ids = np.repeat(np.arange(n), 16)
        obj = np.tile(np.arange(16), n)
        features = e.features(ids, z["s"][ids] + k, obj)
        pred, ds, choices = forecast(state, features, refs[j].ravel())
        ledgers.append(
            (pred.reshape(7, n, 16), ds.reshape(n, 16), choices.reshape(4, n, 16))
        )
    preds, delta, choices = map(np.stack, zip(*ledgers))
    # K is shared across branches; L takes exactly 9 possible values. Archive
    # choices losslessly. Floating point live probe values stored as float32.
    return dict(
        actions=actions,
        online=np.packbits(q, axis=1),
        phase_loss=np.array(phases),
        old=preds[:, 1],
        recent=np.rint(preds[:, 2] * 100).astype(np.int8),
        current=preds[:, 6].astype(np.float32),
        keepout=np.packbits(choices, axis=-1),
        advantage=delta[TIMES.index(24)],
    )


def experiment(z, model, state, stress):
    results = [
        assess(z, model, state, np.full(len(z["x"]), j), stress)
        for j in range(len(BRANCH))
    ]
    data = {name: np.stack([item[name] for item in results]) for name in results[0]}
    assert np.all(data["old"] == data["old"][:1])
    data["old"] = data["old"][0]
    for name in ("recent", "current", "keepout"):
        np.testing.assert_array_equal(data[name][0, :2], data[name][2, :2])
        np.testing.assert_array_equal(data[name][0, :4], data[name][1, :4])
    return data


def run(seed):
    model = base(seed)
    state, history = train(seed, model)
    seeds = np.arange(seed + 1000, seed + 1000 + N)
    z = panel(seeds)
    results = dict(**history, **state, **z, seeds=seeds)
    for stress, key in enumerate(("main", "stress")):
        data = experiment(z, model, state, stress)
        results.update({key + "_" + k: v for k, v in data.items()})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False)
    for seed in FITS:
        target = folder / f"{seed}.npz"
        np.savez_compressed(target, **run(seed))
        print(target, target.stat().st_size, flush=True)
