"""Exploratory negative control for blocking growth when a new module is useful."""

import csv
import json
from pathlib import Path
import numpy as np
from unittest.mock import patch
from audit24 import replay, write
from trial24 import JOBS, Task, rng
from measure24 import per


def contrast(seed, z):
    a, _ = replay(z, seed)
    c = z["cuts"]
    # C and T are observationally identical until the sixth outcome.
    prefix = slice(c[4], c[4] + 6)
    for k in ("rows", "rowsscore"):
        np.testing.assert_array_equal(z[k][0, prefix], z[k][3, prefix])
    layout = z["layouts"][3]
    log = []
    with patch("agent24.CAP", 0):
        for t in range(c[4], c[5]):
            pos, key, q, base, u, v = z["obs"][t]
            action = a.choose(int(q), u, v)
            rec = layout[list(action[:2])]
            ledger = z["ledger"][t, rec].copy()
            if np.isnan(ledger).any():
                task = Task(seed, int(pos), z["words"].tolist())
                ledger = np.array([task.read(k) for k in rec])
            a.observe(ledger[:, 0], base)
            log.append([*action, *ledger[:, 0], float(rec[0] == key), ledger[0, 1]])
    x = np.array(log)
    return dict(
        log=x, maps=np.array(a.maps), w=a.gate.w, p=a.gate.p, count=np.array(a.count)
    )


def main():
    with open("lives.csv") as f:
        rows = list(csv.DictReader(f))
    keys = (
        "repaired",
        "repair_block_growth",
        "return_hits",
        "return_hits_block",
        "return_old_hits",
        "return_old_hits_block",
        "return_mse",
        "return_mse_block",
        "fault_mse",
        "fault_mse_block",
    )
    table = {k: np.array([float(r[k]) for r in rows]) for k in keys}
    table["repaired_block"] = table.pop("repair_block_growth")
    table["return_quota"] = table["return_old_hits"] >= 12
    table["return_quota_block"] = table["return_old_hits_block"] >= 12
    actual = []
    blocked = []
    for group in range(6):
        ex = {}
        for seed in JOBS[group * 5 : group * 5 + 5]:
            with np.load(f"raw/life{seed}.npz") as f:
                z = dict(f)
            values = contrast(seed, z)
            ex.update({k + str(seed): v for k, v in values.items()})
            actual.append(per(z)["CX"][0, 1])
            blocked.append(values["log"][:, 8].mean())
        path = Path(f"contrast{group}.npz")
        if path.exists():
            with np.load(path) as old:
                assert set(ex) == set(old.files)
                for k, v in ex.items():
                    np.testing.assert_array_equal(v, old[k], strict=True)
        else:
            np.savez_compressed(path, **ex)
    table["C_mse"] = np.array(actual)
    table["C_mse_block"] = np.array(blocked)
    out = {}
    idx = rng(24, 245).integers(30, size=(5000, 30))
    for k, x in table.items():
        if k.endswith("_block"):
            continue
        y = table[k + "_block"]
        d = y.astype(float) - x
        out[k] = dict(
            usual=float(x.mean()),
            blocked=float(y.mean()),
            change=[
                float(d.mean()),
                *np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
            ],
        )
    out["C_per_life"] = dict(zip(map(str, JOBS), np.array(blocked).tolist()))
    write("exploratory.json", json.dumps(out, indent=2) + "\n")
    del out["C_per_life"]
    print(out)


if __name__ == "__main__":
    main()
