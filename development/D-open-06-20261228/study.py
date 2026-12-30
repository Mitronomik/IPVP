"""Run Open 06 in a new directory. No parameter selection on test trajectories."""

from pathlib import Path
import argparse
import numpy as np
from agent import Memory, examples, top, periodic, predict, score, adjust, read, pack
from panels import training_data, train, exam, past, stack, SEEDS, N, T, MODES

POLICIES = ("online", "frozen", "locked", "periodic", "from_stable", "from_volatile")


def warm(state, data):
    m = Memory(data[:, :48])
    w = np.zeros((len(data), 49))
    queries = []
    for panel in data[:, 48:].transpose(1, 0, 2):
        h, p, _ = predict(state, m.inputs(), w)
        q = top(p)
        d = read(panel, q)
        w = adjust(w, h, p, q, d)
        m.update(q, d)
        queries.append(pack(q))
    return np.stack(queries, 1), w


def evaluate(state, panels, carry):
    # Batch over policy, world and mode. Rows never exchange gradients or memories.
    b = N * len(MODES)
    data = np.tile(panels.reshape(b, 48 + T, 6), (len(POLICIES), 1, 1))
    m = Memory(data[:, :48])
    locked = top(m.local.mean(2))
    w = np.zeros((len(data), 49))
    w[4 * b :] = np.repeat(carry, len(MODES), axis=0)
    actions = []
    shadow = []
    probs = []
    for k, panel in enumerate(data[:, 48:].transpose(1, 0, 2)):
        h, p, base = predict(state, m.inputs(), w)
        q = top(p)
        q[2 * b : 3 * b] = locked[2 * b : 3 * b]
        if (k + 1) % 5 == 0:
            q[3 * b : 4 * b] = periodic(q[3 * b : 4 * b], m.age[3 * b : 4 * b])
        # Counterfactual decisions use identical factual features from frozen.
        shadow.append(
            [
                pack(top(score(h[b : 2 * b], base + w[j * b : (j + 1) * b])))
                for j in (4, 5)
            ]
        )
        d = read(panel, q)
        w[:b] = adjust(w[:b], h[:b], p[:b], q[:b], d[:b])
        actions.append(pack(q))
        probs.append(p[:b].astype(np.float32))
        m.update(q, d)
    return dict(
        actions=np.stack(actions, 1).reshape(len(POLICIES), N, -1, T),
        same_facts=np.stack(shadow, 2).reshape(2, N, -1, T),
        p=np.stack(probs, 1).reshape(N, -1, T, 5),
        final=w[:b].reshape(N, -1, 49),
    )


def run(seed):
    data, q, rates = training_data(seed)
    state = train(seed, *examples(data, q))
    seeds = np.arange(seed + 1000, seed + 1000 + N)
    panels, y, roles, s = stack(exam(int(i)) for i in seeds)
    history = np.stack(stack(past(int(i) + 1000, 240, 1 / 24) for i in seeds))
    decisions, carry = warm(state, history.reshape(-1, 288, 6))
    result = evaluate(state, panels, carry)
    return dict(
        **state,
        **result,
        seeds=seeds,
        reports=panels,
        truth=y,
        roles=roles,
        start=s,
        past=history,
        prior_actions=decisions.reshape(2, N, 240),
        carry=carry.reshape(2, N, 49),
        train_panels=data,
        train_queries=q.astype(np.uint8),
        rates=rates,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    out = parser.parse_args().destination
    out.mkdir(exist_ok=False)
    for seed in SEEDS:
        target = out / f"{seed}.npz"
        np.savez_compressed(target, **run(seed))
        print(target, target.stat().st_size, flush=True)
