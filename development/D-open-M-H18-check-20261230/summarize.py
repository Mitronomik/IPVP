"""Read-only, paired analysis of the complete base-model test grid."""

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

SERIES = [range(start, start + 10) for start in (2910101, 2920101, 2930101)]
MODES = "search window full commit current blank shuffled recent".split()
REPEATS = range(16)
GRID = set(product(REPEATS, "AFSRTNOLXH", MODES))
DRAWS = 10_000


def line(rows):
    grid = {}
    for row in rows:
        key = row["i"], row["path"], row["mode"]
        if type(key[0]) is not int or key not in GRID or key in grid:
            raise ValueError(f"Unexpected or duplicate cell {key}")
        grid[key] = row
    if grid.keys() != GRID:
        raise ValueError(f"Incomplete grid, missing {len(GRID - grid.keys())} cells")

    def mean(paths, mode, field):
        return np.mean([grid[i, p, mode][field] for i, p in product(REPEATS, paths)])

    out = {m: mean("SLX", m, "J") for m in MODES}
    full_rows = [grid[i, p, "full"] for i, p in product(REPEATS, "SLX")]
    out["same_cost_gain"] = np.mean(
        [r["same_cost_window"]["J"] - r["J"] for r in full_rows]
    )
    out["address_changes"] = sum(r["same_cost_window"]["switched"] for r in full_rows)
    for path, field in (
        ("A", "J"),
        ("F", "J"),
        ("N", "extra96"),
        ("R", "extra64"),
        ("S", "cycle"),
    ):
        for mode in ("full", "search"):
            out[path, mode] = mean(path, mode, field)

    for name, fields in (
        ("paid_fork", ("purchase_gain", "record_gain", "journal_gain")),
        ("revision_fork", ("gain",)),
    ):
        events = [grid[i, "S", "full"][name] for i in REPEATS]
        out[name] = sum(e is not None for e in events)
        for field in fields:
            gains = np.array([0.0 if e is None else e[field] for e in events])
            out[field] = gains.mean()
            out[field, "helpful"] = (gains > 0).sum()
            out[field, "harmful"] = (gains < 0).sum()
    if not np.isfinite(list(out.values())).all():
        raise ValueError("Non-finite measurement")
    return out


def series(lines, seeds):
    data = {k: np.array([lines[s][k] for s in seeds]) for k in lines[seeds[0]]}
    sample = np.random.default_rng(seeds[0]).integers(
        len(seeds), size=(DRAWS, len(seeds))
    )

    def estimate(values, denominator=None):
        value = values.mean()
        draws = values[sample].mean(axis=1)
        if denominator is not None:
            # Ratio of means. Do not silently drop undefined bootstrap draws.
            divisor = denominator[sample].mean(axis=1)
            value = value / denominator.mean() if denominator.mean() else None
            if (divisor == 0).any():
                return dict(estimate=value, ci95=None)
            draws /= divisor
        return dict(estimate=value, ci95=np.percentile(draws, [2.5, 97.5]).tolist())

    comparisons = {}
    for mode in MODES:
        if mode != "full":
            delta = data[mode] - data["full"]
            comparisons[mode] = dict(
                gain=estimate(delta), relative_gain=estimate(delta, data[mode])
            )

    def pair(path):
        full, search = data[path, "full"], data[path, "search"]
        return dict(
            full=estimate(full),
            search=estimate(search),
            full_minus_search=estimate(full - search),
        )

    forks = {name: int(data[name].sum()) for name in ("paid_fork", "revision_fork")}
    for name in ("paid_fork", "revision_fork"):
        forks[name + "_lines"] = int((data[name] > 0).sum())
    for field in ("purchase_gain", "record_gain", "journal_gain", "gain"):
        forks[field] = dict(
            **estimate(data[field]),
            helpful=int(data[field, "helpful"].sum()),
            harmful=int(data[field, "harmful"].sum()),
        )
    return dict(
        seeds=list(seeds),
        J={m: estimate(data[m]) for m in MODES},
        vs_full=comparisons,
        same_cost_window=dict(
            gain=estimate(data["same_cost_gain"]),
            address_changes=int(data["address_changes"].sum()),
        ),
        A=dict(J_full_over_search=estimate(data["A", "full"], data["A", "search"])),
        F=dict(J_full_over_search=estimate(data["F", "full"], data["F", "search"])),
        N=dict(extra96=pair("N")),
        R=dict(extra64=pair("R")),
        S=dict(cycle=pair("S"), fork=forks),
    )


def summarize(root):
    lines = {}
    protocol = None
    expected = {s for seeds in SERIES for s in seeds}
    for path in sorted(Path(root).rglob("metrics.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["model"] != "base":
            continue
        seed = result["seed"]
        if type(seed) is not int or seed not in expected or seed in lines:
            raise ValueError(f"Unexpected or duplicate base seed {seed}")
        settings = result.get("schema"), result.get("episodes")
        if protocol is not None and settings != protocol:
            raise ValueError("Mixed model schemas or training episode counts")
        protocol = settings
        lines[seed] = line(result["rows"])
    if lines.keys() != expected:
        raise ValueError(f"Missing base seeds {sorted(expected - lines.keys())}")
    return dict(
        bootstrap_draws=DRAWS, series=[series(lines, seeds) for seeds in SERIES]
    )


def growth(root):
    """Four matched continuations under one head-training MAC ceiling."""
    variants = ("fixed", "reject", "reset", "accept")
    expected = {(seed, m) for seeds in SERIES for seed in seeds for m in variants}
    values, parents, bills, settings = {}, {}, {}, set()
    for path in sorted(Path(root).rglob("metrics.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        m, seed = result["model"], result["seed"]
        if m not in variants:
            continue
        key = seed, m
        if key not in expected or key in values:
            raise ValueError(f"Unknown or duplicate transfer panel {key}")
        settings.add((result["schema"], result["episodes"], result["limit_macs"]))
        if parents.setdefault(seed, result["base_id"]) != result["base_id"]:
            raise ValueError("Different parents")
        bill = result["charged_macs"]
        if not 0 < bill <= result["limit_macs"]:
            raise ValueError("Invalid trial cost")
        if m != "fixed" and bills.setdefault(seed, (bill, result["trial"])) != (
            bill,
            result["trial"],
        ):
            raise ValueError("Different paid trials")
        rows = result["rows"]
        grid = {(r["i"], r["path"], r["mode"]): r["J"] for r in rows}
        if len(grid) != len(rows) or grid.keys() != {k for k in GRID if k[2] == "full"}:
            raise ValueError("Incomplete or duplicated transfer test grid")
        if not np.isfinite(list(grid.values())).all():
            raise ValueError("Invalid scores")
        values[key] = {
            ps: np.mean([grid[i, p, "full"] for i, p in product(REPEATS, ps)])
            for ps in ["SLX", "A", "F"]
        }
        values[key]["macs"] = bill
    if values.keys() != expected or len(settings) != 1:
        raise ValueError("Incomplete or inconsistent transfer panels")
    groups = []
    for seeds in SERIES:
        sample = np.random.default_rng(seeds[0]).integers(
            len(seeds), size=(DRAWS, len(seeds))
        )

        def data(method, field):
            return np.array([values[s, method][field] for s in seeds])

        comparisons = {}
        for m in ("reset", "fixed", "reject"):
            delta = data(m, "SLX") - data("accept", "SLX")
            comparisons[m] = dict(
                gain=delta.mean(),
                ci95=np.percentile(delta[sample].mean(axis=1), [2.5, 97.5]).tolist(),
                **{
                    f"J_{p}_accept_over_control": data("accept", p).mean()
                    / data(m, p).mean()
                    if data(m, p).mean()
                    else None
                    for p in ("A", "F")
                },
            )
        groups.append(
            dict(
                seeds=list(seeds),
                vs_accept=comparisons,
                charged_macs={m: float(data(m, "macs").mean()) for m in variants},
            )
        )
    return dict(bootstrap_draws=DRAWS, series=groups)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "--transfer":
            report = growth(sys.argv[2])
        elif len(sys.argv) == 2:
            report = summarize(sys.argv[1])
        else:
            raise ValueError("Usage: python3 -B summarize.py [--transfer] ROOT")
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}))
        sys.exit(1)
