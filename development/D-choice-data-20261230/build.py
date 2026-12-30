"""Export deterministic target table and descriptive counts. No fitting."""

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import numpy as np
from collect import ACTIONS, PARTS
from dataset import choice


def counts(values):
    return {arm: int(v) for arm, v in zip(ACTIONS, values.sum(axis=0))}


def coverage(j):
    allowed = np.isfinite(j)
    growth = allowed[:, 3]
    best = j == np.nanmin(j, -1, keepdims=True)
    threshold = np.nanmin(j[:, [0, 1, 3]], -1) - np.nanmin(j[:, [2, 4]], -1)
    gap = np.diff(np.sort(j, axis=1)[:, :2], axis=1)
    by_price = {}
    for c in (0.0, 0.001, 0.005, 0.01, 0.02, 0.05):
        priced = j + np.array([0, 0, c, 0, c])
        by_price[str(c)] = counts(priced == np.nanmin(priced, -1, keepdims=True))
    return dict(
        starts=len(j) // 4,
        states=len(j),
        eligible_growth=int(growth.sum()),
        alternatives=int(allowed.sum()),
        ties=int((best.sum(-1) > 1).sum()),
        best_free=counts(best),
        best_free_growth_allowed=counts(best[growth]),
        best_free_capped=counts(best[~growth]),
        growth_beats_fixed_replay=int((j[:, 3] < j[:, 1]).sum()),
        growth_beats_fixed_new=int((j[:, 4] < j[:, 2]).sum()),
        gap_under_1e_4=int((gap < 0.0001).sum()),
        threshold_q25_median_q75=np.quantile(threshold, [0.25, 0.5, 0.75]).tolist(),
        best_by_hypothetical_price=by_price,
    )


def render():
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        [
            "part",
            "seed",
            "line",
            "t",
            "H20_part",
            "H20_seed",
            "H20_line",
            "width",
            "can_grow",
            *["J_" + a for a in ACTIONS],
            "best_free",
            "margin",
            "threshold",
            "gain_GR_over_R",
            "gain_GN_over_N",
            "gain_N_over_R",
            "gain_GN_over_GR",
            *["old_" + a for a in ACTIONS],
        ]
    )

    def cell(x):
        return "" if np.isnan(x) else float(x)

    summary = {}
    jall = []
    mac = 0
    for part in PARTS:
        keys, obs, labels = choice(part)
        loss = labels["j0"]
        jall.append(loss.reshape(-1, 5))
        summary[part] = coverage(jall[-1])
        mac += int(np.nansum(labels["mac"]))
        for i, t in np.ndindex(loss.shape[:2]):
            j = loss[i, t]
            margin = np.diff(np.sort(j)[:2])[0]
            actions = "|".join(
                a for a, ok in zip(ACTIONS, labels["optimal"][i, t]) if ok
            )
            gains = (j[1] - j[3], j[2] - j[4], j[1] - j[2], j[3] - j[4])
            writer.writerow(
                [
                    part,
                    *keys["H19"][i],
                    t,
                    PARTS[part][0],
                    *keys["H20"][i],
                    round(12 * obs["x"][i, t, 0]),
                    int(obs["available"][i, t, 3]),
                    *map(cell, j),
                    actions,
                    margin,
                    labels["threshold"][i, t],
                    *map(cell, gains),
                    *map(cell, labels["old"][i, t].mean(-1)),
                ]
            )
    summary["all"] = coverage(np.concatenate(jall))
    summary["all"]["optimization_MAC"] = mac - 12000 * summary["all"]["alternatives"]
    summary["all"]["charged_MAC"] = mac
    return table.getvalue().encode(), (
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    ).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False, parents=True)
    table, report = render()
    with (folder / "labels.csv.gz").open("xb") as f:
        with gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0) as out:
            out.write(table)
    (folder / "summary.json").write_bytes(report)
