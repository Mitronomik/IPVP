"""Open 10C. Fit the realized value of proposals without changing their order."""

from pathlib import Path
import argparse
import json
import numpy as np
from active10 import path, all_first, POLICIES, changed_response
from lab10 import N, SEEDS, PRICE, MODES, batch, rng, take
from measure10 import acquisition, ci


def pava(x, y):
    # Each block stores sums of scores, outcomes and counts.
    blocks = []
    for i in np.argsort(x, kind="stable"):
        blocks.append(np.array([x[i], y[i], 1.0]))
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[1] / a[2] < b[1] / b[2] and a[0] / a[2] < b[0] / b[2]:
                break
            blocks[-2:] = [a + b]
    sums = np.stack(blocks)
    return sums[:, 0] / sums[:, 2], sums[:, 1] / sums[:, 2], sums[:, 2]


def calibration(seed, net):
    seeds = np.arange(seed + 9000, seed + 9512)
    losses, actions, scores, _ = path(batch(seeds, "training"), net, "learned", None)
    gains = losses[:, :-1] - losses[:, 1:]
    xs, ys, counts = pava(scores.ravel(), gains.ravel())
    return dict(
        train_seeds=seeds,
        scores=scores,
        gains=gains,
        actions=actions.astype(np.uint8),
        xs=xs,
        ys=ys,
        counts=counts,
    )


def run(seed):
    with np.load(f"raw/{seed}.npz") as f:
        net = {k: f[k] for k in ("mu", "sd", "a", "b", "c", "e")}
    archive = calibration(seed, net)
    seeds = np.arange(seed + 10000, seed + 10000 + N)
    archive["seeds"] = seeds
    order = rng(seed, 108).random((N, 12))
    records = [dict(seeds=seeds), dict(seeds=seeds)]
    effects = {}
    for mode in MODES:
        z = batch(seeds, mode)
        paths = [path(z, net, p, order) for p in POLICIES]
        losses, actions, values, _ = map(np.stack, zip(*paths))
        first = all_first(z)
        scores = values[0]
        changed = changed_response(z, net, actions[0, :, 0])
        calibrated = np.interp(scores, archive["xs"], archive["ys"])
        archive[mode + "_actions"] = actions.astype(np.uint8)
        archive[mode + "_score"] = scores
        paid = []
        for j, v in enumerate((scores, calibrated)):
            counts = (v > PRICE).cumprod(1).sum(1)
            rec = dict(
                loss=losses,
                actions=actions,
                value=v,
                count=counts,
                first=first,
                labels=z["labels"],
                missing=z["missing"],
                changed=changed,
            )
            records[j].update({mode + "_" + k: item for k, item in rec.items()})
            paid.append(take(losses[0], counts) + PRICE * counts)
        archive[mode + "_paid"] = np.stack(paid)
        effects[mode] = paid[0] - paid[1]
    result = {
        name: acquisition(record, seed)
        for name, record in zip(("original", "calibrated"), records)
    }
    mixed = (
        effects["full"] + 0.5 * (effects["gap"] + effects["twin"]) + effects["double"]
    ) / 3
    result["improvement"] = ci(mixed, rng(seed, 106).integers(N, size=(5000, N)))
    return archive, result


def summary(reports):
    return json.dumps(reports, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False)
    reports = {}
    for seed in SEEDS:
        data, reports[seed] = run(seed)
        np.savez_compressed(folder / f"{seed}.npz", **data)
    (folder / "summary.json").write_text(summary(reports))
