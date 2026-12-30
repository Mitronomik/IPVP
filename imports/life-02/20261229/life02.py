"""L02-20261229. Four variants paired with the original Life 0.1 controls."""

import argparse
import copy
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = ROOT if (ROOT / "Life" / "life.py").is_file() else ROOT.parent
sys.path.insert(0, str(BASE / "Life"))
sys.dont_write_bytecode = True
import life
from life import np, d0

if life.CODE != "2c8a55283987b4c73a76a92c1e1f84ba077016afd50e96241c6183468167302d":
    raise ValueError("Life 0.1 code changed")

SEEDS = (2026122902, 2026122903, 2026122904)
VARIANTS = ("v02", "open", "delay", "pooled")
MODES = ("v01", "fixed3", "fixed12", "rule") + VARIANTS
CAP = 3_400_000
RUNS = [(seed, i) for seed in SEEDS for i in range(16)]


def novel(seed, line):
    r = life.stream(seed, line, 100, 22)
    p = r.uniform(-0.85, 0.85, (128, 2))
    v = r.uniform(-0.6, 0.6, (128, 2))
    u = r.uniform(-1, 1, (128, 10, 2))
    xs, ys = [], []
    for a in u.transpose(1, 0, 2):
        xs.append(np.concatenate([p, a], axis=1))
        v = 0.65 * v + 0.45 * a - 0.25 * p[:, ::-1]
        p = np.tanh(0.8 * p + 0.6 * v + 0.25 * np.sin(3 * a))
        ys.append(p)
    return np.stack(xs, axis=1), np.stack(ys, axis=1)


def permitted(mode, slow, g):
    if mode == "open":
        return True
    if mode == "delay":
        return g >= 13
    return len(slow) == 3 and sum(slow) >= 2


def proposal(parent, s, rng, allow):
    if allow or parent.n == 12:
        return life.propose(parent, s, rng)
    score = (1 + np.array(s["wins"])) / (2 + np.array(s["attempts"]))
    score[0] = 0
    prob = 0.8 * score / score.sum() + np.array([0.0, 0.1, 0.1])
    i = int(rng.choice(3, p=prob))
    child, lr = copy.deepcopy(parent), s["lr"]
    if i == 1:
        lr = float(rng.choice([x for x in (0.015, 0.03, 0.06, 0.12, 0.24) if x != lr]))
    elif i == 2:
        for a in child.arrays():
            a += rng.normal(0, 0.012, a.shape)
    else:
        raise AssertionError("closed gate")
    return i, child, lr, prob.tolist()


def accepted(first, second, archive, op, pooled):
    if second is None or second[1] >= second[0]:
        return False
    if first[1] >= first[0] or first[1] > (0.95 if op == 0 else 0.99) * first[0]:
        return False
    if not archive:
        return True
    if pooled:
        return sum(b for _, b in archive) <= 1.05 * sum(a for a, _ in archive)
    return all(b <= 1.05 * a for a, b in archive)


def update(mode, s, rng, g, batch, val, fresh, old):
    p = s["model"]
    allow = permitted(mode, s["slow"], g)
    i, c, lr, prob = proposal(p, s, rng, allow)
    budget = 0

    def loss(model, x):
        nonlocal budget
        budget += d0.forecast_macs(model, x)
        return model.loss(x)

    before = loss(p, val)
    for model, rate in ((p, s["lr"]), (c, lr)):
        for _ in range(6):
            budget += model.train(batch, rate)
    first = [loss(m, val) for m in (p, c)]
    second, archive = None, []
    if first[1] < first[0] and first[1] <= (0.95 if i == 0 else 0.99) * first[0]:
        second = [loss(m, fresh) for m in (p, c)]
        archive = [[loss(m, x) for m in (p, c)] for x in old]
    take = accepted(first, second, archive, i, mode == "pooled")
    s["attempts"][i] += 1
    if take:
        s["wins"][i] += 1
        s["model"], s["lr"] = c, lr
    s["slow"] = (s["slow"] + [first[0] > 0.01 and first[0] > 0.9 * before])[-3:]
    return dict(
        operation=life.OPS[i],
        probabilities=prob,
        proposed_lr=lr,
        parent_n=p.n,
        candidate_n=c.n,
        accepted=take,
        first=first,
        fresh=second,
        archive=archive,
        macs=budget,
        before=before,
        gate=allow,
        lr=s["lr"],
    )


def simulate(seed, line, steps=100):
    baseline = life.initial(seed, line + 1)["population"][line]
    variants = {
        k: dict(
            model=d0.RNN.from_serial(baseline["models"]["life"]),
            slow=[],
            wins=[0] * 3,
            attempts=[0] * 3,
            lr=0.06,
        )
        for k in VARIANTS
    }
    memory, journal, tensors, widths = [], [], [], []

    def store(models):
        widths.append([m.n for m in models])
        tensors.extend(a.ravel().copy() for m in models for a in m.arrays())

    store(
        [d0.RNN.from_serial(baseline["models"][k]) for k in life.MODES]
        + [v["model"] for v in variants.values()]
    )
    for g in range(1, steps + 1):
        ref = life.step(line, baseline, seed, g, memory)
        mse = [ref["mse"][k] for k in life.MODES]
        mac = [ref["macs"][k] for k in life.MODES]
        models = [d0.RNN.from_serial(baseline["models"][k]) for k in life.MODES]
        events = {
            "v01": {k: v for k, v in ref.items() if k not in ("mse", "macs", "line")}
        }
        events["v01"]["lr"] = baseline["lr"]
        now = life.observed(seed, line, g)
        prev = [life.observed(seed, line, t) for t in memory]
        batch = d0.concat(d0.split(now, 0, 24), *(d0.split(x, 0, 4) for x in prev))
        old = [d0.split(x, 36, 40) for x in prev]
        for mode, s in variants.items():
            e = update(
                mode,
                s,
                life.stream(seed, line, g, 30),
                g,
                batch,
                d0.split(now, 24, 36),
                d0.split(now, 36),
                old,
            )
            events[mode] = e
            mac.append(e.pop("macs"))
            models.append(s["model"])
        panels = [life.exam(seed, line, g, law) for law in range(2)]
        mse.extend([m.loss(x) for x in panels] for m in models[4:])
        if max(mac) > CAP or not np.isfinite(mse).all():
            raise ValueError((seed, line, g, mac))
        store(models)
        journal.append(dict(g=g, history=memory, events=events, mse=mse, mac=mac))
        memory = ([1] + list(range(g - 2, g + 1))) if g > 4 else memory + [g]
    test = novel(seed, line)
    doc = dict(
        seed=seed,
        line=line,
        modes=MODES,
        events=journal,
        transfer=[m.loss(test) for m in models],
        numpy=np.__version__,
    )
    return dict(
        weights=np.concatenate(tensors),
        widths=np.array(widths, np.uint8),
        journal=np.frombuffer(life.encode(doc), dtype=np.uint8),
    )


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return json.loads(f["journal"].tobytes()), f["widths"], f["weights"]


def run(folder, seed, line, replay):
    out = folder / f"{seed}-{line:02}.npz"
    arrays = simulate(seed, line)
    if replay:
        with np.load(out, allow_pickle=False) as z:
            if set(z.files) != set(arrays):
                raise ValueError(out)
            for key, arr in arrays.items():
                np.testing.assert_array_equal(z[key], arr, strict=True)
                if z[key].tobytes() != arr.tobytes():
                    raise ValueError((out, key))
    else:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
            p = Path(tmp.name)
            try:
                np.savez_compressed(tmp, **arrays)
                tmp.flush()
                os.fsync(tmp.fileno())
                os.link(p, out)
            finally:
                p.unlink(missing_ok=True)
    return out.name, hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    args = parser.parse_args()
    if not args.replay:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [
            pool.submit(run, args.folder, seed, line, args.replay)
            for seed, line in RUNS
        ]
        for job in jobs:
            print("REPLAY" if args.replay else "RAW", *job.result(), flush=True)
