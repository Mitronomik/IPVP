"""Run live D0 and a learned context-dependent forecast on identical observation tapes."""

import argparse
from pathlib import Path
import numpy as np
from world08 import (
    FITS,
    N,
    S,
    TIMES,
    BRANCH,
    lesson,
    observations,
    panel,
    pretrained,
)
from reader08 import forward, play, probe, learn

METHODS = ("reader", "open07", "local32", "blocked")


def forecasts(s, f, v):
    p, h = forward(s, f)
    # Same network and features, renormalized without the four lagged experts.
    logits = h[..., 4:, :] @ s["c"]
    weights = np.exp(logits - logits.max(-1, keepdims=True))
    block = (weights * v[..., 4:]).sum(-1) / weights.sum(-1)
    pred = (p * v).sum(-1)
    return np.sign(np.stack([pred, v[..., 4], v[..., 6], block])).astype(np.int8), p


def condition(z, shift, s, w):
    y = observations(z, shift)
    actions = []
    history = []
    tests = []
    mass = []
    invert = []
    snapshots = []
    for j in range(len(BRANCH)):
        x = z["x"][:, j]
        a, tr, cache = play(w, x, y[:, j], z["feat"], [S + t for t in TIMES])
        actions.append(a)
        seq = []
        for start in range(0, len(tr), 16):
            f, v, _ = [np.stack(col, axis=1) for col in zip(*tr[start : start + 16])]
            seq.append(forecasts(s, f, v)[0])
        history.append(np.concatenate(seq, axis=2))
        probes = []
        for t in TIMES:
            state = cache[S + t]
            f, v = probe(state, z["feat"])
            signs, p = forecasts(s, f, v)
            probes.append(signs)
            if t == 32:
                past = state[0]
                snapshots.append(past)
                # Opaque slot numbers only. Evaluator identifies A and B offline.
                mass.append(p[..., :4].copy())
                contributions = p * v
                invert.append(
                    np.sign(
                        contributions.sum(-1, keepdims=True)
                        - 2 * contributions[..., :4]
                    ).astype(np.int8)
                )
        tests.append(np.stack(probes, axis=2))
    snapshots = np.stack(snapshots)
    assert np.all(snapshots == snapshots[0])
    # Record occupancy using actual D0 slot creations up to the delayed checkpoint.
    valid = np.stack(
        [(actions[0][:, : S + 32 - 48] == 4 + k).any(1) for k in range(4)], 1
    )
    return dict(
        actions=np.stack(actions),
        pred=np.stack(history),
        probes=np.stack(tests),
        mass=np.stack(mass),
        inverted=np.stack(invert),
        past=snapshots[0],
        valid=valid,
    )


def run(seed):
    w = pretrained(seed)
    train = lesson(seed)
    a, tr, _ = play(w, train["train_x"], train["train_y"], train["train_feat"])
    s = learn(seed, tr)
    del tr
    seeds = np.arange(seed + 1000, seed + 1000 + N)
    z = panel(seeds)
    results = dict(**train, **z, **s, seeds=seeds, base=w, train_actions=a)
    for shift, label in enumerate(("main", "stress")):
        results.update(
            {label + "_" + k: v for k, v in condition(z, shift, s, w).items()}
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    folder = parser.parse_args().out
    folder.mkdir(exist_ok=False)
    for seed in FITS:
        target = folder / f"{seed}.npz"
        np.savez_compressed(target, **run(seed))
        print(target, target.stat().st_size, flush=True)
