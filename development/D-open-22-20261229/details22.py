"""Post-hoc descriptive breakdown. Upper bounds use labels, never fed to an agent."""

from pathlib import Path
from collections import Counter
import json
import numpy as np
from trial22 import SEEDS, library, LIMIT


def describe():
    bins = Counter()
    curves = []
    sample = {}
    for s in SEEDS:
        for i in range(10):
            seed = s + 100 + i
            with np.load(f"raw/life{seed}.npz") as f:
                c = f["cuts"]
                words = library(s, i)
                birth = f["birth0_0"]
                m = f["maps0_0"]
                rows = f["rows"][0]
                b = f["layouts"][1]
                obs = f["observed"]
                bins["tasks"] += len(rows)
                bins["stable_tasks"] += int(c[-1])
                ids = np.flatnonzero((birth > c[1]) & (birth <= c[2]))
                bins["saved"] += len(ids)
                bins["has_B"] += int(bool(len(ids)))
                bins["end_B_over_half"] += int(rows[c[2] - 24 : c[2], 0, 7].sum() >= 12)
                bins["alarm_both_A_and_C"] += int(
                    all(
                        (
                            f["rows"][j, c[2] + 1 : c[2] + 12, 0, 3]
                            == rows[c[2] - 1, 0, 2]
                        ).any()
                        for j in (0, 1)
                    )
                )
                bins["max_archive"] = max(bins["max_archive"], len(birth) - 1)
                bins["full_map"] += int(
                    np.any((b[m[ids].argmax(2)] == np.arange(6)).all(1))
                )
                curves.append(np.stack([rows[c[j] : c[j] + 80, :, 7] for j in (2, 3)]))
                sub = slice(c[3], c[3] + LIMIT)
                y = obs[sub, 0].astype(int)
                q = obs[sub, 1].astype(int)
                states = rows[sub, 0, 2].astype(int)
                chosen = np.isin(states, ids)
                delivered = b[rows[sub, 0, 0].astype(int)]
                hits = delivered == y
                np.testing.assert_array_equal(hits, rows[sub, 0, 7])
                errors = rows[sub, 0, 8]
                by_map = b[m[ids].argmax(2)[:, q]]
                possible = np.max((by_map == y).sum(1), initial=0)
                usable = (by_map == y).any(0)
                bins["could"] += int(possible >= 12)
                bins["oracle_single_correct"] += int(possible)
                bins["archive_available_queries"] += int(usable.sum())
                bins["archive_used"] += int(chosen.sum())
                bins["exact"] += int((chosen & hits).sum())
                bins["nonarchive_exact"] += int((~chosen & hits).sum())
                bins["omitted"] += int((usable & ~chosen).sum())
                bins["different"] += int((usable & chosen & ~hits).sum())
                bins["prefix"] += sum(
                    int(u and a != h and words[h].startswith(words[a]))
                    for u, a, h in zip(chosen, y, delivered)
                )
                bins["useful_error"] += int((chosen & ~hits & (errors < 0.02)).sum())
                if (chosen & hits).sum() < 12:
                    label = (
                        "no_single_map"
                        if possible < 12
                        else (
                            "few_calls" if chosen.sum() < 12 else "insufficient_correct"
                        )
                    )
                    bins[label] += 1
                    if label not in sample:
                        sample[label] = dict(
                            seed=seed,
                            saved=ids.tolist(),
                            times=birth[ids].tolist(),
                            calls=int(chosen.sum()),
                            exact=int((chosen & hits).sum()),
                            best=int(possible),
                        )
    return (
        json.dumps(
            dict(
                counts=dict(bins),
                examples=sample,
                by_eight=np.stack(curves)
                .reshape(len(curves), 2, 10, 8, 5)
                .mean((0, 3))
                .tolist(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    path = Path("diagnostics.json")
    text = describe()
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)
    print(text[:1500])
