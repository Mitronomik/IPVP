"""Evaluate the frozen forecasts. Cause names and prices enter only here."""

from pathlib import Path
import numpy as np
import csv
import json
from worlds import rng, CAUSES, PROBES
from observer import observations, controls, nearest, logloss, PAIRS, BITS, K


def ci(v):
    x = np.asarray(v).reshape(32, -1).mean(1)
    idx = rng(904).integers(len(x), size=(5000, len(x)))
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def matrix(y, a, n):
    m = np.zeros((n, n), int)
    np.add.at(m, (y, a), 1)
    return m


def nll(p, y):
    return -np.log(np.maximum(1e-14, p[np.arange(len(y)), y]))


def inspect(rep, tag, model, d):
    results = {}
    p = d["posterior"]
    ctrl = controls(model, observations(d), d)
    fixed = int(model["fixed"]) - 5
    results["fixed"] = list(PAIRS[fixed])
    centers = model["centers"]
    raw = d["exam"]
    z = logloss(raw)
    y = nearest(z, centers)
    n = len(z)
    ids = np.arange(n)
    causes = ids // 2 % 6
    # Training labels are used only for this external readout, after fitting.
    readout = matrix(model["labels"], np.arange(len(model["labels"])) // 2 % 6, K)[
        :, :6
    ]
    results["readout_counts"] = readout.tolist()
    readout = readout / readout.sum(1, keepdims=True)
    label_probs = p @ readout
    results["cause_hit"] = [ci(t == causes) for t in label_probs.argmax(2).T]
    results["cause_matrix"] = matrix(causes, label_probs[:, 2].argmax(1), 6).tolist()
    results["class_counts"] = np.bincount(y, minlength=K).tolist()
    scores = {
        "prior": p[:, 0],
        "first": p[:, 1],
        "selected": p[:, 2],
        "no_self": ctrl["hidden"],
        "twin": ctrl["swapped"],
        "fixed": ctrl["pairs"][:, fixed],
        "all": ctrl["all_open"],
    }
    losses = {k: nll(v, y) for k, v in scores.items()}
    losses["random"] = np.stack(
        [nll(q, y) for q in ctrl["pairs"].transpose(1, 0, 2)], 1
    ).mean(1)
    results["nll"] = {k: ci(v) for k, v in losses.items()}
    results["nll_delta"] = {
        k: ci(losses["selected"] - losses[k])
        for k in ("prior", "first", "random", "fixed", "all")
    }
    results["nll_reduction"] = {
        k: float(1 - losses["selected"].mean() / losses[k].mean())
        for k in ("prior", "first", "random", "fixed")
    }
    results["top_hit"] = [ci(t == y) for t in p.argmax(2).T]
    results["entropy"] = [
        ci(-(q * np.log(np.maximum(q, 1e-14))).sum(1)) for q in p.transpose(1, 0, 2)
    ]
    results["deferred"] = [int(np.sum(q < 0.80)) for q in p.max(2).T]
    results["confident_wrong"] = [
        int(np.sum((q.max(1) >= 0.80) & (q.argmax(1) != y)))
        for q in p.transpose(1, 0, 2)
    ]
    one, two = p[:, 1].argmax(1), p[:, 2].argmax(1)
    wrong = one != y
    correct = two == y
    changed = one != two
    repaired = int(np.sum(wrong & correct))
    spoiled = int(np.sum(~wrong & ~correct))
    results["revision"] = dict(
        wrong=int(wrong.sum()),
        repaired=repaired,
        spoiled=spoiled,
        changed=int(changed.sum()),
        wrong_to_wrong=int((changed & wrong & ~correct).sum()),
        fraction=float(repaired / wrong.sum()) if wrong.any() else None,
    )
    a = causes >= 3
    err = {k: ((v @ centers - z) ** 2).mean(1) for k, v in scores.items()}
    results["forecast_error"] = {k: ci(v) for k, v in err.items()}
    results["self_error"] = {k: ci(v[a]) for k, v in err.items()}
    results["self_delta"] = {
        k: ci((err["selected"] - err[k])[a]) for k in ("no_self", "twin")
    }
    improvement = {
        k: float(1 - err["selected"][a].mean() / err[k][a].mean())
        for k in ("no_self", "twin")
    }
    results["self_improvement"] = improvement

    def benefit(vals):
        return vals[:, 1] - vals[:, 3]

    def twin_diff(vals):
        pair = benefit(vals)[a].reshape(-1, 2)
        return pair[:, 0] - pair[:, 1]

    observed = twin_diff(raw)
    pred = twin_diff(d["forecast"][:, 2])
    results["twin"] = dict(
        sign=ci(observed * pred > 0),
        actual_gap=ci(observed),
        predicted_gap=ci(pred),
        always_narrow=ci(observed > 0),
        reversed=ci(observed * twin_diff(ctrl["swapped"] @ model["raw"]) > 0),
        simple_worlds_gap=ci(
            benefit(raw)[~a].reshape(-1, 2)[:, 0]
            - benefit(raw)[~a].reshape(-1, 2)[:, 1]
        ),
    )
    m = d["masks"]
    first = m[:, 1] - 1
    second = (BITS[m[:, 2]] - BITS[m[:, 1]]).argmax(1)
    results["query_matrix"] = matrix(first, second, 4).tolist()
    results["pair_counts"] = np.bincount(m[:, 2] - 5, minlength=6).tolist()
    results["selection_fraction"] = ci(m[:, 2] == fixed + 5)
    results["by_cause"] = {}
    for j, cause in enumerate(CAUSES):
        ix = causes == j
        results["by_cause"][cause] = dict(
            hit=ci(label_probs[ix, 2].argmax(1) == j),
            initial=ci(losses["prior"][ix]),
            final=ci(losses["selected"][ix]),
            selected=ci(err["selected"][ix]),
            swapped=ci(err["twin"][ix]),
        )
    # No re-inference after price reveal.
    prediction = d["forecast"][:, 2]
    choices = []
    results["price"] = {}
    for name, price in [
        ("free", np.zeros(5)),
        ("high", np.array([0.0, 0.004, 0.012, 0.022, 0.030])),
    ]:
        chosen = (prediction + price).argmin(1)
        oracle = (raw + price).argmin(1)
        value = (raw + price)[ids, chosen]
        results["price"][name] = dict(
            mse=ci(raw[ids, chosen]),
            risk=ci(value),
            regret=ci(value - (raw + price).min(1)),
            oracle_hit=ci(chosen == oracle),
            expansion=ci(chosen >= 3),
            frequencies=np.bincount(chosen, minlength=5).tolist(),
        )
        choices.append(chosen)
    results["price"]["changed"] = ci(choices[0] != choices[1])
    reduction = results["nll_reduction"]
    results["checks"] = dict(
        own=improvement["no_self"] >= 0.10,
        swap=improvement["twin"] >= 0.15,
        twins=bool(4 * np.count_nonzero(observed * pred > 0) >= 3 * len(pred)),
        information=reduction["prior"] >= 0.20,
        abstain=results["deferred"][0] >= 0.9 * n,
        revise=bool(
            wrong.any() and repaired >= 0.35 * wrong.sum() and repaired > spoiled
        ),
        random=reduction["random"] >= 0.05,
        fixed=reduction["fixed"] >= -0.05,
        causes=results["cause_hit"][-1][0] >= 0.50,
    )
    results["passed"] = all(results["checks"].values())
    rows = [
        dict(
            rep=rep,
            panel=tag,
            seed=int(d["seeds"][i // 12]),
            case=CAUSES[causes[i]],
            width=i % 2 + 1,
            query1=PROBES[first[i]],
            query2=PROBES[second[i]],
            h0=int(p[i, 0].argmax()),
            h1=int(one[i]),
            h2=int(two[i]),
            target=int(y[i]),
            deferred=int(p[i, 2].max() < 0.8),
            cause_readout=CAUSES[label_probs[i, 2].argmax()],
            actual_gain=benefit(raw)[i],
            expected_gain=benefit(prediction)[i],
            free=choices[0][i],
            costly=choices[1][i],
            nll=losses["selected"][i],
        )
        for i in ids
    ]
    return results, rows


def main():
    report = {}
    rows = []
    for rep in [1, 2]:
        model = dict(np.load(f"raw/{rep}-model.npz"))
        for tag in "IT":
            d = dict(np.load(f"raw/{rep}-{tag}.npz"))
            stats, new = inspect(rep, tag, model, d)
            report[str(rep) + tag] = stats
            rows.extend(new)
            for k in (
                "checks",
                "self_improvement",
                "twin",
                "revision",
                "nll_reduction",
                "cause_hit",
                "deferred",
                "query_matrix",
            ):
                print(rep, tag, k, stats[k])
    report["passed"] = all(s["passed"] for s in report.values())
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with open("test_cases.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
