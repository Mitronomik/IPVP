"""Descriptive analysis after the confirmatory readout. Independent scalar replay of fast weights."""

from pathlib import Path
import csv
import numpy as np
from streams import SEEDS, exam
from metrics import assignment


def prefix(x, feedback, actions, pred, ends):
    weights = np.zeros((4, 16), int)
    born = np.full(4, -1)
    states = []
    for t in range(ends[2]):
        code = int(actions[t])
        slot = code % 4
        if code >= 4:
            born[slot] = t
            weights[slot] = 0
            for u in range(max(0, t - 12), t):
                weights[slot, x[u]] += feedback[u]
            weights[slot] = np.clip(weights[slot], -4, 4)
        assert weights[slot, x[t]] == pred[t]
        weights[slot, x[t]] = max(-4, min(4, weights[slot, x[t]] + int(feedback[t])))
        if t + 1 in ends:
            states.append((weights.copy(), born.copy()))
    return states


def rows(seed, key):
    with np.load(f"raw/{seed}.npz") as f:
        z = dict(f)
    snap = z[key + "_snapshot"][0]
    ids, good = assignment(snap, z[key + "_valid"][0], z[key + "_laws"])
    for i, world in enumerate(z["seeds"]):
        x, y, noise, ends, laws = exam(int(world), key == "shift")
        a = z[key + "_actions"][0, i, 0]
        p = z[key + "_pred"][:, i]
        states = prefix(x, y[0] * noise, a, p[0, 0], ends)
        np.testing.assert_array_equal(states[-1][0], snap[i])
        s = ends[2]
        unseen = s + np.unique(x[s : s + 24], return_index=True)[1]
        for j in (0, 1):
            slot = ids[i, j]
            quality = (1 + np.sign(states[j][0][slot]) @ laws[j] / 16) / 2
            continuous = (
                good[i, j]
                and quality >= 13 / 16
                and states[j][1][slot] == states[-1][1][slot]
            )

            def correct(k, b):
                return ((1 + np.sign(p[k, b, unseen]) * y[b, unseen]) / 2).mean()

            yield [
                seed,
                key,
                world,
                "AB"[j],
                int(continuous),
                len(unseen),
                correct(0, j),
                correct(2, j),
                correct(0, 2),
                int((a[:s] >= 4).sum()),
            ]


def write(root):
    with (root / "continuity.csv").open("w") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            [
                "training",
                "condition",
                "world",
                "return",
                "same_good_instance",
                "distinct",
                "bank_first",
                "erase_first",
                "novel_first",
                "opens_in_prefix",
            ]
        )
        for seed in SEEDS:
            for key in ("main", "shift"):
                out.writerows(rows(seed, key))


if __name__ == "__main__":
    write(Path("derived"))
