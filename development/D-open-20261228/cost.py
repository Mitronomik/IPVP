"""IPVP-D Open 02. Additional preregistered cost ablation, separate from Open 01."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import json
import hashlib
from statistics import mean
import sys
from engine import Agent, Policy, MODES, split, commands, simulate, workshop
from study import exam, evaluate
from analyze import metrics, ci, write


class PricedPolicy(Policy):
    price = 0.0

    def choose(self, x, valid, r):
        a, val, upper = super().choose(x, valid, r)
        if upper <= self.price:
            return "keep", self.price, self.price
        return a, val, upper


def restore(state):
    a = Agent.restore(state)
    if "price" in state:
        p = PricedPolicy()
        p.prec, p.b = a.policy.prec, a.policy.b
        p.price = state["price"]
        a.policy = p
    return a


GROUPS = (*MODES, "priced", "shadow3")


def trial(seed):
    models = {
        k: Agent(seed, {"priced": "learned", "shadow3": "fixed3"}.get(k, k))
        for k in GROUPS
    }
    models["priced"].policy = PricedPolicy()
    rec = {
        k: dict(
            stage="cost",
            case="M",
            seed=seed,
            mode=k,
            initial=a.model.serial(),
            trace=[],
            checkpoints=[],
        )
        for k, a in models.items()
    }
    for i in range(30):
        k = i // 6
        p, v, u = commands(seed, i)
        data = simulate(p, v, u[:, 0], workshop(seed, k))
        digest = hashlib.sha256(b"".join(z.tobytes() for z in data)).hexdigest()
        current = exam(seed, i, k, "M")
        if i % 6 >= 4:
            panel = {str(j): exam(seed, i, j, "M") for j in range(k + 1)}
            transfer = exam(seed, i, k, "M", True)
        tax = None
        for name, a in models.items():
            if name == "shadow3":
                a.limit = 500000 - tax
            b, pair = a.observe(split(data, 0, 16), split(data, 16))
            if name == "learned":
                tax = b["selection"] + b["policy_cost"]
            if name == "shadow3":
                b["withheld"] = tax
                a.limit = 500000
            if name == "priced":
                b["price"] = a.policy.price
                gain = (
                    0.0
                    if b["baseline"] is None
                    else max(0.0, 1 - b["baseline"] / max(1e-12, b["error"]))
                )
                a.policy.price = 0.5 * a.policy.price + 0.25 * gain
            b.update(level=k, experience=digest)
            if pair:
                new, base = pair
                b["pair"] = [base.loss(current[0]), new.loss(current[0])]
            if i % 6 >= 4:
                b["exam"] = {j: evaluate(a.model, d) for j, d in panel.items()}
                b["transfer"] = evaluate(a.model, transfer)
            rec[name]["trace"].append(b)
            if i % 6 == 5:
                rec[name]["checkpoints"].append(a.model.serial())
    for name, a in models.items():
        rec[name]["final"] = a.state()
        if name == "priced":
            rec[name]["final"]["price"] = a.policy.price
    return list(rec.values())


def report(f):
    results = [json.loads(line) for line in gzip.open(f)]
    assert [(r["seed"], r["mode"]) for r in results] == [
        (s, m) for s in range(4101, 4117) for m in GROUPS
    ]
    sig = {}
    for r in results:
        t = r["trace"]
        assert len(t) == 30 and all(
            b["mac"] + b.get("withheld", 0) <= 500000 for b in t
        )
        stream = [b["experience"] for b in t]
        assert sig.setdefault(r["seed"], stream) == stream
        assert restore(r["final"]).model.serial() == r["checkpoints"][-1]
    rows = [
        dict(**metrics(r), keep=sum(b["action"] == "keep" for b in r["trace"]))
        for r in results
    ]
    by = {m: [r for r in rows if r["mode"] == m] for m in GROUPS}

    def fraction(r):
        return r["selection"] / r["mac"]

    d = {}
    for m, rr in by.items():
        d[m] = {
            k: mean(r[k] for r in rr)
            for k in [
                "mse",
                "old",
                "transfer",
                "effect",
                "mac",
                "keep",
                "retained",
                "params",
                "policy",
            ]
        }
        d[m]["useful_seeds"] = sum(r["benefit"] > 0 for r in rr)
        d[m]["share"] = mean(map(fraction, rr))
    for mode, base in [("priced", "learned"), ("shadow3", "fixed3")]:
        pairs = list(zip(by[mode], by[base]))
        d[mode]["delta_ci"] = ci([a["mse"] - b["mse"] for a, b in pairs])
        d[mode]["pairs"] = sum(
            (
                a["mse"] <= 0.95 * b["mse"]
                if mode == "priced"
                else a["mse"] >= 1.05 * b["mse"]
            )
            for a, b in pairs
        )
    d["primary"] = (
        d["priced"]["pairs"] >= 12
        and d["learned"]["share"] - d["priced"]["share"] >= 0.1
    )
    d["secondary"] = d["shadow3"]["pairs"] >= 12
    write("cost_runs.csv", rows)
    Path("cost_summary.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(d, indent=2))


if __name__ == "__main__":
    f = Path(sys.argv[1])
    if "--run" in sys.argv:
        with f.open("xb") as out, ProcessPoolExecutor(4) as pool:
            for rows in pool.map(trial, range(4101, 4117)):
                s = "".join(
                    json.dumps(
                        r, separators=(",", ":"), sort_keys=True, allow_nan=False
                    )
                    + "\n"
                    for r in rows
                )
                out.write(gzip.compress(s.encode(), compresslevel=6, mtime=0))
    report(f)
