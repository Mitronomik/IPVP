"""Exploratory analyses chosen after reading summary.json. No refit."""

import json
import numpy as np
from agent28 import JOBS, PATHS, BUDGET, UNIT, MARGIN, rng
from measure28 import costs, address
from trials28 import unrelated
from audit26 import table, write


def diagnostics(z, seed):
    clean, paid, units, loss, J = costs(z)
    n = clean.shape[1]
    cases = []
    c = z["cuts"]
    offer = z["offers"]
    gains = z["pred"][:, 0, :, 1]
    pair = z["ledger"][np.arange(n)[None, :, None], address(z, 0)]
    sham = np.array([unrelated(z["bank"], o) for o in offer])
    test = np.where(
        (offer[:, 0] == z["good"])[None, :, None], pair[:, :, :, 2], sham[None]
    )
    pick = (test[:, :, 1] < test[:, :, 0]).astype(int)
    value = clean[:, :, 0] - clean[:, :, 1]
    ledger = []
    for r, name in enumerate(PATHS):
        buy = paid[r, :, 0].astype(bool)
        spend = units[r, :, 0]
        balance = BUDGET - np.cumsum(spend)
        eligible = gains[r] > offer[:, 1] * UNIT
        # Release 12 initially, then one credit per six completed requests.
        paced = np.zeros(n, bool)
        used = 0
        for t in range(n):
            price = int(offer[t, 1])
            if eligible[t] and used + price <= min(BUDGET, 12 + t // 6):
                used += price
                paced[t] = True
        extra = clean[r, np.arange(n), pick[r]] + offer[:, 1] * UNIT
        hybrid = np.where(buy, extra, loss[r, :, 10])
        smooth = np.where(paced, extra, loss[r, :, 1])
        cases.append(
            dict(
                seed=seed,
                path=name,
                n=n,
                checks=int(buy.sum()),
                spent=int(spend.sum()),
                pre_X=int(spend[: c[4]].sum()),
                empty_X=int(balance[c[4] - 1] == 0),
                empty_end=int(balance[-1] == 0),
                last=int(np.flatnonzero(buy)[-1] + 1) if buy.any() else 0,
                missed=int((eligible & ~buy).sum()),
                better=int((value[r] >= MARGIN).sum()),
                found=int(((value[r] >= MARGIN) & buy).sum()),
                second=int((buy & pick[r].astype(bool)).sum()),
                helped=int((buy & (value[r] * pick[r] > offer[:, 1] * UNIT)).sum()),
                X_checks=int(buy[c[4] : c[5]].sum()),
                back_checks=int(buy[c[5] : c[5] + 24].sum()),
                paced_units=used,
                pace_X=int(paced[c[4] : c[5]].sum()),
                v18=J[r, :, 1].mean(),
                value=J[r, :, 0].mean(),
                fit48=J[r, :, 10].mean(),
                hybrid=hybrid.mean(),
                paced=smooth.mean(),
            )
        )
        ledger.append(np.packbits(paced))
    return cases, np.stack(ledger)


def main():
    rows = []
    records = {}
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz") as f:
            cases, bits = diagnostics(dict(f), seed)
        records[str(seed)] = bits.tolist()
        rows.extend(cases)
    table("paths.csv", rows)
    write("pace.json", json.dumps(records) + "\n")
    totals = {k: sum(r[k] for r in rows) for k in list(rows[0])[2:-5]}
    losses = {
        k: np.array([r[k] for r in rows]).reshape(-1, 6).mean(1)
        for k in list(rows[0])[-5:]
    }
    out = dict(totals=totals, mean={k: v.mean() for k, v in losses.items()})
    idx = rng(28, 289).integers(30, size=(5000, 30))
    for k, j in (
        ("paced", "value"),
        ("hybrid", "fit48"),
        ("value", "v18"),
        ("fit48", "value"),
    ):
        d = losses[j] - losses[k]
        out[k + "_vs_" + j] = dict(
            wins=int((d > 0).sum()),
            diff=float(d.mean()),
            ci=np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist(),
        )
    write("diagnostics.json", json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
