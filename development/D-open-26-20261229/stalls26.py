"""Exploratory intervention after inspecting the primary result. No refit."""

import json
from pathlib import Path
import numpy as np
from agent26 import Player, JOBS, PATHS, Task, damage, load, rng
from audit26 import table, write
from measure26 import per


class Guard(Player):
    def __init__(self, seed, w):
        super().__init__(seed, "long", w)
        self.streak = 0
        self.hit_limit = False

    def decide(self, context, u):
        op = super().decide(context, u)
        x, valid, *rest = context
        other = [i for i in valid if i not in (0, 3)]
        if (
            self.streak >= 8
            and len(self.evidence) == 8
            and sum(v[3] == 0 for v in self.evidence) >= 6
            and op in (0, 3)
            and other
        ):
            op = super().decide((x, other, *rest), u)
            self.hit_limit = True
        self.streak = self.streak + 1 if op in (0, 3) else 0
        return op


def run(seed, z):
    original = per(z)
    ledger = z["ledger"].copy()
    words = z["words"].tolist()
    c = z["cuts"]
    actions = np.empty((len(PATHS), c[-1], 4), np.int8)
    clean = np.empty((len(PATHS), c[-1]))
    switches = []
    extra = []
    data = {}
    for r, path in enumerate(PATHS):
        a = Guard(seed, load(z, "round1_0_"))
        for t, (pos, _, q, base, u, v) in enumerate(z["obs"]):
            if r == 4 and t == c[4]:
                (a, _), data["fault"] = damage(a, z["layouts"][2], int(z["h"]))
            a.hit_limit = False
            move = a.choose(int(q), u, v)
            if a.hit_limit:
                switches.append([r, t, move[3]])
            rec = z["layouts"][z["worlds"][r, t], list(move[:2])]
            for k in rec:
                if np.isnan(ledger[t, k, 0]):
                    ledger[t, k] = Task(seed, int(pos), words).read(k)
                    extra.append([t, k, *ledger[t, k]])
            clean[r, t] = ledger[t, rec[0], 1]
            a.observe(ledger[t, rec, 0], base)
            actions[r, t] = move
        data[f"maps{r}"] = np.stack(a.maps)
        data[f"born{r}"] = np.array(a.born)
    data.update(
        rows=actions,
        switches=np.array(switches, dtype=int).reshape(-1, 3),
        extra=np.array(extra).reshape(-1, 4),
    )
    costs = [x[c[4] : c[5]].mean() for x in clean[:5]] + [
        clean[0, c[5] : c[5] + 24].mean()
    ]
    if not switches:
        np.testing.assert_array_equal(actions, z["rows"][:, :, 0])
        np.testing.assert_allclose(np.mean(costs), original["primary"][0])
    row = dict(
        seed=seed,
        base=original["primary"][0],
        guard=np.mean(costs),
        changes=len(switches),
        probes=int(original["actions"][0, 3]),
        calls=sum(original["actions"][0]),
    )
    return data, row


def main():
    rows = []
    for group in range(3):
        data = {}
        for seed in JOBS[10 * group : 10 * group + 10]:
            with np.load(f"raw/life{seed}.npz") as f:
                z = dict(f)
            trace, r = run(seed, z)
            rows.append(r)
            data.update({str(seed) + k: v for k, v in trace.items()})
        file = Path(f"guard{group}.npz")
        if file.exists():
            with np.load(file) as old:
                assert set(data) == set(old.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, old[k], strict=True)
        else:
            np.savez_compressed(file, **data)
    table("guard.csv", rows)
    base, guard, counts = [
        np.array([r[k] for r in rows]) for k in ("base", "guard", "changes")
    ]
    gain = base - guard
    idx = rng(26, 269).integers(30, size=(5000, 30))
    s = dict(
        original=float(base.mean()),
        guard=float(guard.mean()),
        affected=int(sum(counts > 0)),
        changes=int(counts.sum()),
        better=int(sum(gain > 1e-10)),
        worse=int(sum(gain < -1e-10)),
        large=int(sum(guard >= 0.08)),
        gain=[
            float(gain.mean()),
            *np.quantile(gain[idx].mean(1), [0.025, 0.975]).tolist(),
        ],
    )
    write("guard.json", json.dumps(s, indent=2) + "\n")
    print(s)


if __name__ == "__main__":
    main()
