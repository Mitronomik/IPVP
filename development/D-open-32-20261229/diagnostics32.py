"""Exploratory paired continuations. Never used for selection of the policy."""

import json
from copy import copy
import numpy as np
from agent32 import JOBS, N, Review, describe
from trials32 import control, args_for
from measure32 import ledger
from audit26 import table, write


def fork(a):
    b = copy(a)
    b.base = copy(a.base)
    b.x = a.x.copy()
    b.history = list(a.history)
    b.base.gate = a.base.gate.copy()
    return b


def analyze(seed, z, twins):
    c, d, e = z["cuts"]
    cand, test, paid, units, loss, j = ledger(z)
    args = args_for(seed, z)
    rows = list(map(describe, z["rows"]))
    out = dict(
        seed=seed,
        primary_gain=(j[1:5, :, 3] - j[1:5, :, 0]).mean(),
        replace_gain=(j[1:5, :, 2] - j[1:5, :, 0]).mean(),
        R_gain=(j[4, :, 5] - j[4, :, 0]).mean(),
        R_sham=(j[4, :, 6] - j[4, :, 0]).mean(),
        R_post_test=int(test[4, e:, 0].any()),
        R_post_none=int(not cand[4, -64:, 0].any()),
        R_no_use=int(not (cand[4, e:, 0] & paid[4, e:, 0]).any()),
        C_candidates=int(cand[6, c:, 0].sum()),
        B_exhaust=int(np.argmax(units[5, :, 0].cumsum() == 120)) + 1,
    )
    for r, name, start in [(2, "G", c), (3, "D", d)]:
        audits = np.flatnonzero(test[r, start:, 0]) + start
        vetoes = np.flatnonzero(cand[r, start:, 0] & ~paid[r, start:, 0]) + start
        fp = audits[0] if len(audits) else N
        fv = vetoes[0] if len(vetoes) else N
        out.update(
            {
                name + "_probe": int(fp < N),
                name + "_before": int(fv < fp),
                name + "_after": int(fp < fv < N),
                name + "_same": int(fp == fv < N),
                name + "_never": int(fv == N),
                name + "_left": int(120 - units[r, :, 0].sum()),
            }
        )

        def step(b, t, override=None):
            proposal, bad = control(name, t, c, d, e)
            truth, normal, coin = z["cal"][t]

            def audit(ch):
                return (
                    override
                    if override is not None
                    else int((truth != (coin if bad else normal)).sum())
                )

            def check(ch):
                return int(z["coin"][t] if bad else z["service"][t, ch])

            result, _ = b.choose(
                rows[t], z["gap"][t], int(z["price"][t]), check, audit, 1, proposal
            )
            b.observe(z["cache"][t, :2])
            return result

        agent = Review("review", *args)
        for t in range(N):
            if t >= start and test[r, t, 0]:
                actions = []
                for forced in (0, 2):
                    b = fork(agent)
                    events = [step(b, t, forced)]
                    for u in range(t + 1, min(t + 17, N)):
                        events.append(step(b, u))
                    actions.append(np.asarray(events)[:, 0] >= 0)
                x, y = actions
                assert (int(x[0]), int(y[0])) == tuple(z["events"][r, t, 0, 6:])
                twins.append(
                    dict(
                        seed=seed,
                        path=name,
                        t=t,
                        days=len(x) - 1,
                        clean=int(x[0]),
                        two=int(y[0]),
                        later=int((x[1:] != y[1:]).any()),
                        future_clean=int(x[1:].sum()),
                        future_two=int(y[1:].sum()),
                    )
                )
            assert step(agent, t) == tuple(z["events"][r, t, 0])
    return out


if __name__ == "__main__":
    rows = []
    twins = []
    for seed in JOBS:
        with np.load(f"raw/life{seed}.npz", allow_pickle=False) as f:
            rows.append(analyze(seed, dict(f), twins))
    table("evidence.csv", rows)
    table("forks.csv", twins)
    out = {}
    for k in rows[0]:
        if k == "seed":
            continue
        v = np.array([r[k] for r in rows])
        out[k] = dict(
            mean=float(v.mean()),
            median=float(np.median(v)),
            positive=int((v > 0).sum()),
            sum=float(v.sum()),
        )
    diffs = np.array([r["clean"] - r["two"] for r in twins])
    later = np.array([r["later"] for r in twins])
    out.update(
        total=len(twins),
        lives=len(set(r["seed"] for r in twins)),
        immediate=int((diffs > 0).sum()),
        opposite=int((diffs < 0).sum()),
        only_later=int(((diffs == 0) & (later == 1)).sum()),
        later_lives=len(
            set(r["seed"] for r in twins if r["later"] and r["clean"] == r["two"])
        ),
        delta_future=sum(r["future_clean"] - r["future_two"] for r in twins),
    )
    write("diagnostics.json", json.dumps(out, indent=2, allow_nan=False) + "\n")
    for k, v in out.items():
        print(k, v)
