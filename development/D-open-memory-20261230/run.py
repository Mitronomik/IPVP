"""Opt-in training, explicit trials and locked evaluation. No jobs on import."""

import argparse
import gzip
from hashlib import sha256
import json
from dataclasses import asdict
from pathlib import Path

import torch

from agent import BASELINES, MODES
from bridge import original
from evaluate import compare
from learn import collect, head_data, probe, train
from planner import Planner
from simulator import cuts, make_tape
from transfer import fixed_budget

SCHEMA = "Open-M1"


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")


def fingerprint(weights):
    raw = json.dumps(weights, sort_keys=True, allow_nan=False).encode()
    return sha256(raw).hexdigest()


def load(path):
    item = json.loads(path.read_text(encoding="utf-8"))
    if item["schema"] != SCHEMA or item["seed"] not in original.JOBS:
        raise ValueError("Invalid lineage or model version")
    if item["model"] == "base" and fingerprint(item["weights"]) != item["base_id"]:
        raise ValueError("Mismatched base weights")
    model = Planner.restore(item.pop("weights"))
    return model, item


def fit(seed, count):
    data = collect(seed, "train", count, "AFSN")
    model, curve = train(data, seed)
    return dict(
        schema=SCHEMA,
        seed=seed,
        model="base",
        weights=model.export(),
        base_id=fingerprint(model.export()),
        episodes=count,
        examples=len(data),
        mse=curve,
    )


def transfer(path, decision, budget):
    model, meta = load(path)
    if meta["model"] != "base":
        raise ValueError("The matched probe starts from the original fitted model")
    seed = meta["seed"]
    data = collect(seed, "probe", 4, "SLXH")
    if decision == "fixed":
        result, spent = fixed_budget(model, head_data(model, data), budget_macs=budget)
        report = None
    else:
        current = collect(seed, "current", 4, "SLXH")
        old = collect(seed, "old", 4, "AFAF")
        trial = probe(model, data, current, old, seed, budget)
        report = asdict(trial.report)
        result, spent = trial.resolve(model, decision)
    return {
        **meta,
        "model": decision,
        "weights": result.export(),
        "limit_macs": budget,
        "charged_macs": spent,
        "trial": report,
    }


def exam(path, out, repeats):
    model, meta = load(path)
    seed = meta["seed"]
    out.mkdir(parents=True, exist_ok=False)
    write(out / "model.json", {**meta, "weights": model.export()})
    rows = []
    modes = BASELINES + MODES if meta["model"] == "base" else ("full",)
    with gzip.open(
        out / "decisions.jsonl.gz", "xt", encoding="utf-8", compresslevel=3
    ) as stream:
        for i in range(repeats):
            boundaries = cuts(seed, "test", i)
            for name in original.PATHS:
                tape = make_tape(seed, "test", i, name)
                for mode, (stats, trace) in compare(
                    seed, model, tape, boundaries, modes, diagnose=name == "S"
                ):
                    key = dict(i=i, path=name, mode=mode)
                    rows.append({**key, **stats})
                    stream.write(
                        json.dumps(
                            {**key, "cuts": boundaries, "steps": trace}, allow_nan=False
                        )
                        + "\n"
                    )
    write(out / "metrics.json", {**meta, "rows": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    t = tasks.add_parser("fit", help="Train on new single histories")
    t.add_argument("seed", type=int, choices=original.JOBS)
    t.add_argument("--episodes", type=int, default=64)
    g = tasks.add_parser(
        "transfer", help="Run one explicitly selected control or paid head trial"
    )
    g.add_argument("checkpoint", type=Path)
    g.add_argument("decision", choices=("fixed", "accept", "reject", "reset"))
    g.add_argument("--budget-macs", type=int, required=True)
    e = tasks.add_parser("exam", help="Frozen weights, new tapes, no model selection")
    e.add_argument("checkpoint", type=Path)
    e.add_argument("--repeats", type=int, default=16)
    for task in (t, g, e):
        task.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new destination")
    torch.set_num_threads(1)
    if args.task == "exam":
        if args.repeats < 1:
            parser.error("Need positive repeats")
        exam(args.checkpoint, args.out, args.repeats)
    else:
        if not args.out.parent.is_dir():
            parser.error("Destination parent directory missing")
        item = (
            fit(args.seed, args.episodes)
            if args.task == "fit"
            else transfer(args.checkpoint, args.decision, args.budget_macs)
        )
        write(args.out, item)


if __name__ == "__main__":
    main()
