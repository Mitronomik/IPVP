"""18B. Reuse monitor weights in a fresh life, with no monitor updates or forced audits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from agent18 import Search, make, rng, D, H, RATE
from world18 import SEEDS, World, network
from trial18 import record, FIELDS, CHECK
from measure18 import rows

NAMES = ("transfer", "random", "narrow", "full", "heuristic")


class Transfer(Search):
    def choose(self, audit, estimate, fee, best):
        return estimate > fee, False


class Frequency(Search):
    def choose(self, audit, estimate, fee, best):
        return bool(rng(self.seed, 316, self.t).random() < self.frequency), False


def from_archive(source, index, net, seed, name):
    if name not in NAMES[:2]:
        return make(name, net, seed)
    if name == "random":
        agent = Frequency("frozen", net, seed)
        m = source[f"{index}_metrics"][0]
        agent.frequency = m[FIELDS.index("opened")] / m[FIELDS.index("eligible")]
    else:
        agent = Transfer("frozen", net, seed)
        weights = source[f"{index}_monitor"]
        agent.monitor.hidden = weights[: D * H].reshape(D, H).copy()
        agent.monitor.w = weights[D * H : D * H + H].copy()
    assert not agent.bank and not agent.buf and agent.monitor.updates == 0
    return agent


def run(folder, seed, verify):
    net = network(seed)
    data = {}
    with np.load(f"raw/mixed{seed}.npz") as source:
        for i in range(10):

            def factory(name, net, s):
                return from_archive(source, i, net, s, name)

            z = record(World(seed + 500 + i, "mixed"), net, NAMES, factory)
            assert not z["metrics"][:, FIELDS.index("updates")].any()
            np.testing.assert_array_equal(
                source[f"{i}_monitor"][: D * H + H], z["monitor"][: D * H + H]
            )
            data.update({f"{i}_{key}": v for key, v in z.items()})
    path = folder / f"mixed{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(data) == set(f.files)
            for k, v in data.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    print(path, len(data), flush=True)


def analyze(data, seed):
    idx = rng(seed, 317).integers(len(data), size=(5000, len(data)))

    def ci(x):
        lo, hi = np.quantile(x[idx].mean(1), [0.025, 0.975])
        return [float(x.mean()), float(lo), float(hi)]

    m = np.stack([r["metrics"] for r in data])
    d = {k: m[:, :, i] for i, k in enumerate(FIELDS)}
    out = {}
    for p, k in enumerate(NAMES):
        out[k] = dict(
            life=float(d["life"][:, p].mean()),
            early=float(d["early"][:, p].mean()),
            spent=int(d["spent"][:, p].sum()),
            fraction=float(d["spent"][:, p].sum() / (RATE * d["steps"][:, p].sum())),
            skips=int(d["skips"][:, p].sum()),
            opened=int(d["opened"][:, p].sum()),
            eligible=int(d["eligible"][:, p].sum()),
            gain=ci(d["early"][:, p] - d["early"][:, 0]),
            life_gain=ci(d["life"][:, p] - d["life"][:, 0]),
        )
    gains = []
    for row in data:
        z = row["check"]
        a = {k: z[z[:, 10] == 1, i] for i, k in enumerate(CHECK)}
        assert len(a["t"])
        gains.append(
            np.mean((a["opened"] - a["opened"].mean()) * (a["gain"] - a["fee"]))
        )
    out["same_count"] = ci(np.array(gains))
    out["saving"] = 1 - out["transfer"]["spent"] / out["full"]["spent"]
    out["criteria"] = dict(
        transfer=out["random"]["gain"][1] > 0
        and out["narrow"]["gain"][1] > 0
        and out["saving"] >= 0.1
        and out["transfer"]["early"] <= 1.05 * out["full"]["early"],
        selectivity=out["same_count"][1] > 0,
        heuristic=out["heuristic"]["gain"][1] > 0,
    )
    return out


def report(folder=Path("transfer")):
    out = {}
    all_rows = []
    for seed in SEEDS:
        z = rows(folder, seed, "mixed")
        out[seed] = analyze(z, seed)
        all_rows.extend(z)
    out["pooled"] = analyze(all_rows, 18)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, args.folder, s, args.verify) for s in SEEDS]
        for j in jobs:
            j.result()
    text = report(args.folder)
    path = args.folder / "summary.json"
    if args.verify:
        assert path.read_text() == text
    else:
        path.write_text(text)
