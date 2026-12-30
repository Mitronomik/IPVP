"""One causal stream per library. Scores are chosen before accessing the next interval."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import numpy as np
from agent21 import METHODS, Gate, Memory, propose, rng
from world21 import World, SEEDS

GROUPS = (*METHODS, "learned", "audit", "shuffled", "random")
MODES = ("train", "fault", "clean")


def archive_keys(graph, words):
    z = np.full((2, 2), -1, dtype=np.int16)
    for i, (w, j) in enumerate(graph.keys):
        z[i] = [words.index(w), j]
    return z


def act(panel, gate, shuffled, seed, t):
    scores = gate.estimate(panel)
    control = shuffled.estimate(panel)
    actions = np.array(
        [
            0,
            1,
            2,
            3,
            scores.argmax(),
            panel.audit.argmin(),
            control.argmax(),
            rng(seed, 605, t).integers(4),
        ],
        np.int8,
    )
    return actions, scores, control


def record(world, memory, gates, mode):
    a, b = gates
    rows = []
    checkpoints = []
    for q, (start, end, j) in enumerate(world.windows()):
        bad = bool(mode != "clean" and world.bad[j])
        link = world.index[j] if bad else None
        panel = propose(
            memory.words,
            memory.ranker,
            world.x[start - 60 : start],
            world.y[start - 60 : start],
            link,
        )
        actions, scores, control = act(panel, a, b, world.seed, start)
        pred = panel.predict(world.x[start:end])
        loss = np.mean((pred - world.y[start:end]) ** 2, axis=(1, 2))
        mse = np.mean((pred - world.target[start:end]) ** 2, axis=(1, 2))
        perm = rng(world.seed, 606, start).permutation(4)
        rows.append(
            dict(
                span=[start, end, j, int(world.kind[j]), bad, end > world.cuts[j + 1]],
                choices=actions,
                score=scores,
                control=control,
                loss=loss,
                mse=mse,
                audit=panel.audit,
                ids=np.array(panel.ids, np.int16),
                keys=np.stack([archive_keys(g, memory.words) for g in panel.graphs]),
                cost=panel.cost,
            )
        )
        if mode == "train":
            a.update(panel, loss)
            b.update(panel, loss[perm])
            if q % 20 == 0:
                checkpoints.append(np.stack([a.w, b.w]))
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    out["cuts"] = world.cuts
    if mode == "train":
        out["checkpoints"] = np.stack(checkpoints)
        for controller, prefix in ((a, ""), (b, "shuf_")):
            out.update(
                {
                    prefix + k: np.asarray(v)
                    for k, v in controller.state().items()
                    if prefix == "" or k != "hidden"
                }
            )
    return out


def series(s):
    out = {mode: {} for mode in MODES}
    for i in range(10):
        memory = Memory.saved(s - 100000, i)
        seed = s + 100 + i
        gates = [Gate(seed), Gate(seed)]
        for mode in MODES:
            train = mode == "train"
            w = World(seed if train else seed + 400, memory.words, train)
            row = record(w, memory, gates, mode)
            out[mode].update({f"{i}_{k}": v for k, v in row.items()})
    return out


def run(folder, s, verify):
    for mode, data in series(s).items():
        path = folder / f"{mode}{s}.npz"
        if verify:
            with np.load(path, allow_pickle=False) as f:
                assert set(data) == set(f.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
        print(path, len(data), flush=True)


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
