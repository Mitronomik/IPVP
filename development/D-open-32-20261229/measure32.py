"""Registered scoring, paired on lives. Never imported by the learner."""

import json
from pathlib import Path
import numpy as np
from agent32 import JOBS, SEEDS, N, BUDGET, UNIT, PATHS, METHODS, rng


def ledger(z):
    ch, answer, left, old, alt, obs, t0, t2 = np.moveaxis(
        z["events"].astype(int), -1, 0
    )
    paid = ch >= 0
    test = obs >= 0
    price = z["price"][None, :, None]
    fee = z["modes"][:, :, 1, None]
    units = paid * price + test * fee
    np.testing.assert_array_equal(left, BUDGET - units.cumsum(1))
    assert left.min() >= 0 and np.isin(answer, [0, 1]).all()
    candidate = (old == 0) & (alt == 1)
    assert ((~test) | candidate).all() and (paid <= ((left + units) >= price)).all()
    loss = z["cache"][np.arange(N)[None, :, None], 4 + answer]
    return candidate, test, paid, units, loss, loss + UNIT * units


def per(z):
    candidate, test, paid, units, loss, J = ledger(z)
    c, d, e = z["cuts"]
    event = z["events"]
    use = candidate & paid
    veto = candidate & ~paid
    out = dict(
        path=J.mean(1),
        mse=loss.mean(1),
        checks=paid.sum(1),
        tests=test.sum(1),
        spent=units.sum(1),
        exhausted=(units.sum(1) == BUDGET).astype(float),
        opportunities=candidate.sum(1),
        veto=veto.sum(1),
        accepted=use.sum(1),
        primary=J[[1, 2, 3, 4]].mean((0, 1)),
        gd=J[[2, 3]].mean((0, 1)),
    )
    for i, k in enumerate(PATHS):
        out[k] = out["path"][i]

    def share(x, y):
        return x.sum(0) / np.maximum(1, y.sum(0))

    out["U_accept"] = share(use[1, c:], candidate[1, c:])
    for i in [2, 3, 7, 8]:
        out[PATHS[i] + "_reject"] = share(veto[i, -96:], candidate[i, -96:])
        out[PATHS[i] + "_available"] = candidate[i, -96:].any(0) * 1.0
    window = slice(d, d + 48)
    after = test[3, window].cumsum(0) > 0
    out["D_cycle"] = (
        (use[3, c:d].sum(0) >= 3) & (after & veto[3, window]).any(0)
    ) * 1.0
    post = test[4, e:].cumsum(0) > 0
    out["R_cycle"] = (
        (use[4, c:d].sum(0) >= 3)
        & (veto[4, d:e].sum(0) >= 2)
        & ((post & use[4, e:]).sum(0) >= 3)
    ) * 1.0
    out["R_accept"] = share(use[4, -64:], candidate[4, -64:])
    ab = np.concatenate((event[2, c:], event[3, d:]))
    ok = ab[:, :, 6] >= 0
    out["pairs"] = ok.sum(0)
    out["flip"] = share((ab[:, :, 6] - ab[:, :, 7]) * ok, ok)
    # Unpaid alternatives are read only in this offline local comparison.
    reply = np.where(z["modes"][:, :, 0], z["coin"], z["service"][:, z["q"].argmin()])
    potential = z["cache"][np.arange(N)[None, :], 4 + reply] + UNIT * z["price"]
    delta = potential[:, :, None] - loss
    out["prevented"] = (veto * np.maximum(delta, 0)).sum(1)
    out["missed"] = (veto * np.maximum(-delta, 0)).sum(1)
    return out


def stats(items, seed):
    data = {k: np.stack([i[k] for i in items]) for k in items[0]}
    out = {k: v.mean(0).tolist() for k, v in data.items()}
    idx = rng(seed, 325).integers(len(items), size=(5000, len(items)))
    intervals = {}

    def win(k, m, threshold):
        obj = data[k]
        other = obj[:, METHODS.index(m)]
        diff = other - obj[:, 0]
        lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
        rel = diff.mean() / other.mean()
        intervals[k + "_" + m] = [diff.mean(), lo, hi, rel]
        return bool(rel >= threshold and lo > 0)

    tests = {
        "1_U": out["U_accept"][0] >= 0.75,
        "1_D": out["D_cycle"][0] >= 0.7,
        "1_G_stop": out["G_reject"][0] >= 0.75,
        "1_D_stop": out["D_reject"][0] >= 0.75,
        "1_G_obs": out["G_available"][0] >= 0.8,
        "1_D_obs": out["D_available"][0] >= 0.8,
        "2_pair": out["flip"][0] >= 0.4,
        "2_sham": win("gd", "sham", 0.02),
        "2_no_test": win("gd", "no_test", 0),
        "3_R": out["R_cycle"][0] >= 0.7,
        "3_return": out["R_accept"][0] >= 0.65,
        "3_A": out["A"][0] <= 1.05 * out["A"][2],
        "3_U": out["U"][0] <= 1.05 * out["U"][2],
        "3_B": out["B"][0] <= 1.05 * out["B"][1],
        "4_v22": win("primary", "v22", 0.03),
        "4_replace": win("primary", "replace", 0.03),
        "4_eight": out["primary"][0] <= 1.05 * out["primary"][-1],
        "4_P": out["P_reject"][0] >= 0.6,
        "4_H": out["H_reject"][0] >= 0.6,
    }
    for m in METHODS[1:]:
        win("primary", m, 0)
    out.update(intervals=intervals, criteria=tests, passed=all(tests.values()))
    return out


def report(items):
    return (
        json.dumps(
            dict(
                methods=METHODS,
                paths=PATHS,
                series=[
                    stats(items[i * 10 : i * 10 + 10], s) for i, s in enumerate(SEEDS)
                ],
                pooled=stats(items, 2710000),
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    items = []
    for seed in JOBS:
        with np.load(Path("raw") / f"life{seed}.npz", allow_pickle=False) as z:
            items.append(per(dict(z)))
    with open("summary.json", "x") as f:
        f.write(report(items))
