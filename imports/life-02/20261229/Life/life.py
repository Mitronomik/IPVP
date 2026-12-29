"""IPVP-D Life 0.1. Local, finite, generation-by-generation RNN pilot."""
import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "D-open/development/D-20261228-01/d0.py"
D0_HASH = "ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != D0_HASH:
    raise RuntimeError("Изменилась версия D0. Проверьте исходник перед продолжением.")
sys.dont_write_bytecode = True
sys.path.insert(0, str(SOURCE.parent))
import d0

CODE = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MODES = ("life", "fixed3", "fixed12", "rule")
OPS = ("grow", "rate", "weights")


def stream(seed, line, generation, purpose):
    return np.random.default_rng([seed, line, generation, purpose])


def initial(seed, lines):
    population = []
    for line in range(lines):
        small = d0.RNN.new(3, stream(seed, line, 0, 0))
        big = d0.RNN.new(12, stream(seed, line, 0, 1))
        models = {k: (big if k == "fixed12" else small).serial() for k in MODES}
        population.append(dict(models=models, lr=.06, wins=[0]*3, attempts=[0]*3,
                               streak=0, macs=dict.fromkeys(MODES, 0)))
    return dict(seed=seed, generation=0, population=population, memory=[],
                engine=CODE, d0=D0_HASH, numpy=np.__version__, events=[])


def observed(seed, line, g):
    return d0.world(stream(seed, line, g, 10), 48, ((g-1)//12) % 2)


def exam(seed, line, g, law):
    return d0.world(stream(seed, line, g, 20+law), 32, law)


def passes(first, second, archive):
    return (first[1] < first[0] and first[1] <= .99*first[0]
            and second[1] < second[0]
            and (archive is None or archive[1] <= 1.05*archive[0]))


def propose(parent, state, rng):
    # Smoothed empirical acceptance rates with uniform exploration.
    permitted = np.array([parent.n < 12, True, True])
    scores = (1 + np.array(state["wins"])) / (2 + np.array(state["attempts"]))
    scores *= permitted
    probs = .8 * scores / scores.sum() + .2 * permitted / permitted.sum()
    i = int(rng.choice(3, p=probs))
    child = copy.deepcopy(parent)
    lr = state["lr"]
    if i == 0:
        child = parent.grow(3, rng, cap=12)
    elif i == 1:
        rates = [x for x in (.015, .03, .06, .12, .24) if x != lr]
        lr = float(rng.choice(rates))
    else:
        for a in child.arrays():
            a += rng.normal(0, .012, a.shape)
    return i, child, lr, probs.tolist()


def step(line, state, seed, g, memory):
    data = observed(seed, line, g)
    previous = [observed(seed, line, t) for t in memory]
    # Checkpoints store immutable stream references for past observations.
    batch = d0.concat(d0.split(data, 0, 24), *(d0.split(x, 0, 4) for x in previous))
    val, fresh = d0.split(data, 24, 36), d0.split(data, 36)
    old = d0.concat(*(d0.split(x, 36, 40) for x in previous)) if previous else None
    models = {k: d0.RNN.from_serial(v) for k, v in state["models"].items()}
    cost = dict.fromkeys(MODES, 0)

    def update(key, model, lr, count):
        for _ in range(count):
            cost[key] += model.train(batch, lr)

    def check(key, model, panel):
        cost[key] += d0.forecast_macs(model, panel)
        return model.loss(panel)

    parent = models["life"]
    i, child, lr, probs = propose(parent, state, stream(seed, line, g, 30))
    update("life", parent, state["lr"], 6)
    update("life", child, lr, 6)
    pair = (parent, child)
    first = [check("life", m, val) for m in pair]
    second = archive = None
    accepted = False
    if first[1] < first[0] and first[1] <= .99 * first[0]:
        second = [check("life", m, fresh) for m in pair]
        if old is not None:
            archive = [check("life", m, old) for m in pair]
        accepted = passes(first, second, archive)
    state["attempts"][i] += 1
    if accepted:
        state["wins"][i] += 1
        state["lr"] = lr
        models["life"] = child
    rule = models["rule"]
    if state["streak"] >= 2 and rule.n < 12:
        models["rule"] = rule.grow(3, stream(seed, line, g, 40), cap=12)
        state["streak"] = 0
    for key in MODES[1:]:
        update(key, models[key], .06, 12)
    state["streak"] = state["streak"] + 1 if check("rule", models["rule"], val) > .02 else 0
    state["models"] = {key: m.serial() for key, m in models.items()}
    for key in MODES:
        state["macs"][key] += cost[key]
    # Exam predictions never enter the decision state or training samples.
    exams = [exam(seed, line, g, law) for law in (0, 1)]
    mse = {key: [m.loss(x) for x in exams] for key, m in models.items()}
    return dict(line=line, operation=OPS[i], probabilities=probs, proposed_lr=lr,
                parent_n=parent.n, candidate_n=child.n, accepted=accepted,
                first=first, fresh=second, archive=archive, macs=cost, mse=mse)


def advance(s):
    g = s["generation"] + 1
    if g > 100:
        raise ValueError("Лимит пилота — 100 поколений")
    s["events"] = [step(line, state, s["seed"], g, s["memory"])
                   for line, state in enumerate(s["population"])]
    s["generation"] = g
    memory = s["memory"] + [g]
    s["memory"] = memory if len(memory) <= 4 else memory[:1] + memory[-3:]


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def save(folder, s):
    target = folder / f'g{s["generation"]:03d}.json.gz'
    obj = {"sha256": hashlib.sha256(encode(s)).hexdigest(), "state": s}
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as temp:
        path = Path(temp.name)
        try:
            temp.write(gzip.compress(encode(obj), compresslevel=3, mtime=0))
            temp.flush()
            os.fsync(temp.fileno())
            os.link(path, target)  # Atomic, no overwriting an existing generation.
        finally:
            path.unlink(missing_ok=True)
    return target


def read(path):
    obj = json.loads(gzip.decompress(path.read_bytes()))
    s = obj["state"]
    if obj["sha256"] != hashlib.sha256(encode(s)).hexdigest():
        raise ValueError("Повреждён снимок")
    if s["generation"] != int(path.name[1:4]):
        raise ValueError("Номер поколения не совпал")
    if (s["engine"], s["d0"], s["numpy"]) != (CODE, D0_HASH, np.__version__):
        raise ValueError("Версия кода или NumPy изменилась. Снимок оставлен без изменений.")
    return s


def summary(s):
    pop = s["population"]
    sizes = [len(x["models"]["life"]["b"]) for x in pop]
    wins = np.sum([p["wins"] for p in pop], axis=0).tolist()
    print(f'Поколение {s["generation"]}/100 · линий {len(pop)} · нейронов {min(sizes)}–{max(sizes)}'
          f' · приняты рост / темп / веса {wins}', flush=True)
    if s["events"]:
        for key in MODES:
            mse = np.mean([e["mse"][key] for e in s["events"]], axis=0)
            print(f'  {key:8} MSE двух законов {mse[0]:.6f}  {mse[1]:.6f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["start", "resume", "status"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--to", type=int, default=100)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    folder = args.folder
    if not 1 <= args.to <= 100:
        parser.error("--to от 1 до 100")
    if args.seed is not None and (args.seed < 0 or args.command != "start"):
        parser.error("Начальное число задают только при создании серии")
    if args.command == "start":
        folder.mkdir(parents=True, exist_ok=False)
    if not folder.is_dir():
        parser.error("Нет каталога для продолжения")
    with (folder / ".lock").open("a") as lock:
        if args.command != "status":
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "start":
            s = initial(2026122901 if args.seed is None else args.seed, 16)
            save(folder, s)
        else:
            paths = sorted(folder.glob("g[0-9][0-9][0-9].json.gz"))
            if not paths:
                parser.error("Нет начального снимка")
            s = read(paths[-1])
            if len(paths) != s["generation"] + 1:
                parser.error("Пропущен снимок в истории")
            summary(s)
        if args.command == "status":
            return
        while s["generation"] < args.to:
            advance(s)
            save(folder, s)
            if s["generation"] % 10 == 0 or s["generation"] == args.to:
                summary(s)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Остановлено. Для продолжения используйте resume.")
        sys.exit(130)
    except (OSError, EOFError, ValueError, KeyError) as err:
        sys.exit(f"Остановка Life: {err}")
