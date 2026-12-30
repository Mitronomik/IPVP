"""Descriptive follow-up after the primary readout. Does not change any threshold."""

import csv
from pathlib import Path
import numpy as np
from agent import unpack, votes
from measure import window, picked
from panels import SEEDS, MODES
from study import POLICIES


def profile(z, seed):
    s = z["start"]
    init = z["roles"][:, 0, 0]
    for j, name in enumerate(POLICIES):
        for k, mode in enumerate(MODES):
            actions = z["actions"][j, :, k]
            hit = picked(actions)
            key = z["roles"][:, k, 48:]
            correct = (
                votes(z["reports"][:, k, 48:], unpack(actions)) == z["truth"][:, 48:]
            )
            old = (hit & init[:, None]).sum(2) / 2
            good = (hit & key).sum(2) == 2
            for offset in range(-16, 145, 8):
                size = 8
                if offset + size > 152:
                    raise ValueError

                def rate(x):
                    return float(window(x, s, size, offset).mean())

                yield [seed, name, mode, offset, rate(old), rate(good), rate(correct)]
            yield [seed, name, mode, "entire", old.mean(), good.mean(), correct.mean()]


def specificity(z, seed):
    # Active-phase re-admission of the very same rejected IDs in the stable twin
    # and of a permanently redundant third copy in swap.
    s = z["start"]
    init = z["roles"][:, 0, 0]
    later = window(z["roles"][:, 1, 48:], s, 1)[:, 0]
    for j, name in enumerate(POLICIES):
        hit = picked(z["actions"][j])
        assert np.array_equal(
            window(hit[:, 0], s, 16, -16), window(hit[:, 1], s, 16, -16)
        )
        rejected = ~init & ~window(hit[:, 1], s, 16, -16).any(1)
        for label, group, k in [
            ("promoted", later, 1),
            ("same_ids_stable", later, 0),
            ("still_copy", ~later, 1),
        ]:
            use = window(hit[:, k], s)
            keep = group & rejected
            yield [
                seed,
                name,
                label,
                keep.sum(),
                (keep & use.any(1)).sum(),
                (keep & (use[:, -24:].sum(1) >= 12)).sum(),
            ]


def tables(root):
    for name, fn, header in [
        (
            "profile",
            profile,
            "training,policy,world,offset,old_share,independent_pair,accuracy",
        ),
        (
            "specificity",
            specificity,
            "training,policy,group,rejected,revisited,readmitted",
        ),
    ]:
        with open(root / (name + ".csv"), "w") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(header.split(","))
            for seed in SEEDS:
                with np.load(Path("raw") / f"{seed}.npz") as fz:
                    out.writerows(fn(dict(fz), seed))


if __name__ == "__main__":
    tables(Path("."))


def whole(root):
    from panels import rng

    with open(root / "whole.csv", "w") as out, np.load("derived/by_world.npz") as vals:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["training", "world", "against", "all_224_difference", "low", "high"]
        )
        for seed in SEEDS:
            for mode in MODES:
                first = vals[f"{seed}.online.{mode}.acc"]
                index = rng(seed, 33).integers(len(first), size=(5000, len(first)))
                for control in ("locked", "frozen", "periodic"):
                    delta = first - vals[f"{seed}.{control}.{mode}.acc"]
                    writer.writerow(
                        [
                            seed,
                            mode,
                            control,
                            delta.mean(),
                            *np.quantile(delta[index].mean(1), [0.025, 0.975]),
                        ]
                    )


if __name__ == "__main__":
    whole(Path("."))
