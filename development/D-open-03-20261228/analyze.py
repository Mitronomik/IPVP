"""Prespecified evaluation on complete four-world clusters."""

from pathlib import Path
import csv
import json
import numpy as np
from experiment import VIEWS, OPERATIONS, PRICES, rng

NAMES = "MDSA"


def ci(rows):
    x = np.asarray(rows).reshape(-1, 4).mean(1)
    idx = rng(907).integers(len(x), size=(5000, len(x)))
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def accuracy(y, a):
    confusion = np.zeros((4, 4), int)
    np.add.at(confusion, (y, a), 1)
    return dict(
        correct=int((a == y).sum()),
        accuracy=ci(a == y),
        matrix=confusion.tolist(),
        recall=(confusion.diagonal() / confusion.sum(1)).tolist(),
        false_expand=float(np.mean(a[y != 3] == 3)),
    )


def score(y, a, exam):
    row = np.arange(len(y))
    return dict(
        **accuracy(y, a), mse=ci(exam[row, a]), costed=ci(exam[row, a] + PRICES[a])
    )


def selective(y, p):
    confident = p.max(1) >= 0.80
    return dict(
        coverage=float(confident.mean()),
        n=int(confident.sum()),
        confident_correct=int(np.sum((p.argmax(1) == y) & confident)),
        precision=(
            float(np.mean(p[confident].argmax(1) == y[confident]))
            if confident.any()
            else None
        ),
    )


def panel(log, rep, tag):
    prob = log["prob"]
    n = len(prob)
    y = np.arange(n) % 4
    idx = np.arange(n)
    exam = log["exam"][:, 1:]
    local = log["local"][:, 1:, 2]
    all_choices = dict(
        active=log["active"].argmax(1),
        full=prob[:, 3].argmax(1),
        rule=(local + PRICES).argmin(1),
        rule_free=local.argmin(1),
        oracle=(exam + PRICES).argmin(1),
        oracle_free=exam.argmin(1),
        random=rng(905, rep, int(tag == "T")).integers(4, size=n),
    )
    for j, k in enumerate(OPERATIONS):
        all_choices[k] = np.full(n, j)
    stats = {k: score(y, a, exam) for k, a in all_choices.items()}
    for j, k in enumerate(VIEWS):
        stats["view_" + k] = dict(
            **accuracy(y, prob[:, j].argmax(1)), **selective(y, prob[:, j])
        )
    a = all_choices["active"]
    stats["active"].update(selective(y, log["active"]))
    stats["active"]["queries"] = int(log["ask"].sum())
    stats["active"]["queries_by_cause"] = [
        int(log["ask"][y == i].sum()) for i in range(4)
    ]
    risk = exam + PRICES
    best = min(OPERATIONS, key=lambda k: stats[k]["costed"][0])
    active = stats["active"]
    stats["best_constant"] = best
    stats["paired"] = {}
    for k in ("rule", best, "full", "oracle"):
        b = all_choices[k]
        stats["paired"][k] = dict(
            accuracy=ci((a == y).astype(float) - (b == y).astype(float)),
            mse=ci(exam[idx, a] - exam[idx, b]),
            risk=ci(risk[idx, a] - risk[idx, b]),
        )
    stats["checks"] = dict(
        accuracy=active["accuracy"][0] >= 0.75,
        recall=min(active["recall"]) >= 0.65,
        false_growth=active["false_expand"] <= 0.10,
        precision=(active["precision"] or 0) >= 0.85,
        coverage=active["coverage"] >= 0.60,
        defer=stats["view_signal"]["coverage"] <= 0.1,
        constant=active["costed"][0] <= 0.90 * stats[best]["costed"][0],
        rule=active["costed"][0] <= 1.05 * stats["rule"]["costed"][0],
    )
    stats["passed"] = all(stats["checks"].values())
    stats["initial_mse"] = ci(log["exam"][:, 0])
    stats["mean_loss_by_cause"] = exam.reshape(-1, 4, 4).mean(0).tolist()
    stats["rank_A"] = float(log["rank_floor"][3::4].mean())
    stats["A_better_raw"] = int(np.sum(exam[3::4, 3] < np.min(exam[3::4, :3], 1)))
    stats["A_better_costed"] = int(np.sum(all_choices["oracle"][3::4] == 3))
    stats["A_undetected_costly"] = int(
        np.sum((a[3::4] != 3) & (all_choices["oracle"][3::4] == 3))
    )
    stats["mean_probe_training_MAC"] = int(161280 * (1 + 3 * log["ask"].mean()))
    rows = [
        dict(
            rep=rep,
            panel=tag,
            seed=int(log["seeds"][i // 4]),
            cause=NAMES[y[i]],
            ask=bool(log["ask"][i]),
            confidence=float(log["active"][i].max()),
            **{k: NAMES[v[i]] for k, v in all_choices.items() if k not in OPERATIONS},
            **{
                k: NAMES[prob[i, j].argmax()]
                for j, k in enumerate(VIEWS)
                if k != "full"
            },
            **{"loss_" + k: float(exam[i, j]) for j, k in enumerate(OPERATIONS)},
            rank_floor=float(log["rank_floor"][i]),
        )
        for i in range(n)
    ]
    return stats, rows


def main():
    report = {}
    rows = []
    for rep in [1, 2]:
        tr = np.load(f"raw/{rep}-controller.npz")
        y = np.arange(len(tr["winner"])) % 4
        report[f"train{rep}"] = accuracy(y, tr["winner"])
        for tag in "IT":
            with np.load(f"raw/{rep}-{tag}.npz") as log:
                stats, new = panel(log, rep, tag)
            report[f"{rep}{tag}"] = stats
            rows.extend(new)
            print(rep, tag, stats["checks"], stats["active"])
    report["passed"] = all(report[f"{r}{t}"]["passed"] for r in [1, 2] for t in "IT")
    Path("summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with open("held_out.csv", "w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    main()
