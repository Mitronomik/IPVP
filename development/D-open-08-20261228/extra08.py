"""Descriptive post-readout analysis. No changes to the registered decision."""

from pathlib import Path
import csv
import numpy as np
from reader08 import play, probe
from trial08 import forecasts
from score08 import group, slot, acc
from world08 import FITS, observations, S, TIMES, assignment


def analyze(z, shift):
    key = ("main", "stress")[shift]
    y = observations(z, shift)
    out = {}
    for j in (0, 2):
        x = z["x"][:, j, : S + 32]
        act, _, cache = play(
            z["base"],
            x,
            y[:, j, : S + 32],
            z["feat"],
            [S + t for t in (8, 16, 24, 32)],
            sample=set(),
        )
        for t in (8, 16, 24, 32):
            past = cache[S + t][0]
            valid = np.stack(
                [(act[:, : S + t - 48] == 4 + k).any(1) for k in range(4)], 1
            )
            ids, good = assignment(past, valid, z["laws"])
            f, v = probe(cache[S + t], z["feat"])
            signs, p = forecasts(z, f, v)
            np.testing.assert_equal(signs, z[key + "_probes"][j, :, :, TIMES.index(t)])
            out[f"weight_{j}_{t}"] = slot(p, ids[:, 0]).mean(1) * good[:, 0]
            if t == 8:
                unseen = ~(np.arange(16) == x[:, S : S + 8, None]).any(1)
                mask = unseen & (z["rules"][:, 0] == z["laws"][:, 0])
                for i in (0, 3):
                    out[f"unseen_{j}_{i}"] = group(
                        acc(signs[i], z["rules"][:, j]), mask
                    )
    held = (np.arange(16) == z["held"][:, :, None]).any(1)
    ids, good = assignment(z[key + "_past"], z[key + "_valid"], z["laws"])
    both = []
    perfect = []
    for j in (4, 5):
        original = z[key + "_probes"][j, 0, :, TIMES.index(32)]
        target = z["rules"][:, j]
        damage = []
        for k in (0, 1):
            changed = slot(z[key + "_inverted"][j], ids[:, k])
            own = held & (target == z["laws"][:, k])
            damage.append(
                good[:, k]
                & (group(acc(original, target) - acc(changed, target), own) > 0)
            )
        both.append(damage[0] & damage[1])
        perfect.append(group(acc(original, target), held) == 1)
    out["both_hurt"] = np.mean(both, 0)
    out["perfect"] = np.mean(perfect, 0)
    return out


def cost(root):
    from world08 import rng

    with np.load(root / "worlds.npz") as stats, (root / "early_cost.csv").open(
        "w"
    ) as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["training", "condition", "step", "reader_minus_blocked", "low", "high"]
        )
        for seed in FITS:
            for label in ("main", "stress"):
                for t in (8, 16, 24, 32, 64, 128):

                    def values(policy):
                        return stats[f"{seed}_{label}.{policy}.changed_{t}"]

                    d = values("reader") - values("blocked")
                    idx = rng(seed, 83).integers(len(d), size=(5000, len(d)))
                    writer.writerow(
                        [
                            seed,
                            label,
                            t,
                            d.mean(),
                            *np.quantile(d[idx].mean(1), [0.025, 0.975]),
                        ]
                    )


def write(root):
    cost(root)
    with (root / "exploratory.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["seed", "condition", "measure", "mean"])
        for seed in FITS:
            with np.load(f"raw/{seed}.npz") as a:
                z = dict(a)
            for shift, key in enumerate(("main", "stress")):
                for field, v in analyze(z, shift).items():
                    writer.writerow([seed, key, field, v.mean()])


if __name__ == "__main__":
    write(Path("derived"))
