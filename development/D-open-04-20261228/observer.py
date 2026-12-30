"""Induce outcome hypotheses, infer their probabilities and learn which test to request."""

from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from worlds import rng, episodes
from experiment import Adam, softmax

PAIRS = tuple(combinations(range(4), 2))
MASKS = ((), (0,), (1,), (2,), (3,), *PAIRS, (0, 1, 2, 3))
BITS = np.array([[float(i in mask) for i in range(4)] for mask in MASKS])
K = 8


def logloss(y):
    return np.log(0.001 + y)


def nearest(z, centers):
    return ((z[:, None] - centers[None]) ** 2).sum(-1).argmin(1)


def induce(y, r):
    z = logloss(y)
    centers = [z[r.integers(len(z))]]
    while len(centers) < K:
        dist = ((z[:, None] - np.array(centers)) ** 2).sum(-1).min(1)
        centers.append(z[r.choice(len(z), p=dist / dist.sum())])
    centers = np.stack(centers)
    for _ in range(100):
        lab = nearest(z, centers)
        assert np.all(np.bincount(lab, minlength=K) > 0)
        new = np.stack([z[lab == k].mean(0) for k in range(K)])
        if np.array_equal(new, centers):
            break
        centers = new
    lab = nearest(z, centers)
    raw = np.stack([y[lab == k].mean(0) for k in range(K)])
    return centers, raw, lab


def observations(data):
    return np.column_stack(
        [data["signal"], data["history"], data["probes"].reshape(-1, 8)]
    )


def encode(state, obs, mask, known):
    # Masked measurements have no effect, even when shadow results exist.
    active = np.broadcast_to(BITS[mask], (len(obs), 4))
    keep = np.column_stack(
        [np.ones(len(obs)), known, known, np.repeat(active, 2, axis=1)]
    )
    obs = (logloss(np.where(keep, obs, 0.0)) - state["mean"]) / state["std"]
    return np.column_stack([np.where(keep, obs, 0.0), known, active])


def mlp(x, y, r, classification):
    n, d = x.shape
    out = y.shape[1]
    params = [
        r.normal(0, d**-0.5, (d, 48)),
        np.zeros(48),
        r.normal(0, 48**-0.5, (48, out)),
        np.zeros(out),
    ]
    opt = Adam(params, 0.007)
    a, b, c, e = params
    trace = []
    weights = []
    for i in range(1400):
        idx = r.integers(n, size=192)
        xx = x[idx]
        yy = y[idx]
        h = np.tanh(xx @ a + b)
        val = h @ c + e
        if classification:
            p = softmax(val)
            trace.append(-np.mean(np.sum(yy * np.log(np.maximum(1e-14, p)), axis=1)))
            g = (p - yy) / len(idx)
        else:
            trace.append(np.mean((val - yy) ** 2))
            g = 2 * (val - yy) / yy.size
        q = (g @ c.T) * (1 - h * h)
        opt.step([xx.T @ q, q.sum(0), h.T @ g, g.sum(0)])
        if (i + 1) % 100 == 0:
            weights.append(np.concatenate([w.ravel() for w in params]))
    return dict(a=a, b=b, c=c, e=e, trace=np.array(trace), snapshots=np.stack(weights))


def forward(state, x, prefix):
    a, b, c, e = [state[prefix + k] for k in "abce"]
    return np.tanh(x @ a + b) @ c + e


def training(train, seed):
    r = rng(seed)
    obs = observations(train)
    n = len(obs)
    centers, raw, lab = induce(train["future"], r)
    state = dict(
        centers=centers,
        raw=raw,
        labels=lab,
        mean=logloss(obs).mean(0),
        std=np.maximum(0.05, logloss(obs).std(0)),
    )
    features = np.stack(
        [
            encode(state, obs, j, np.full(n, known))
            for known in [1, 0]
            for j in range(len(MASKS))
        ]
    )
    resp = mlp(
        features.reshape(-1, features.shape[-1]),
        np.tile(np.eye(K)[lab], (len(features), 1)),
        r,
        True,
    )
    state.update({"h_" + k: v for k, v in resp.items()})
    probs = softmax(forward(state, features[: len(MASKS)], "h_"))
    surprisal = -np.log(np.maximum(1e-14, probs[:, np.arange(n), lab]))
    gains = np.zeros((5, n, 4))
    for j in range(5):
        for p in range(4):
            if p not in MASKS[j]:
                k = MASKS.index(tuple(sorted((*MASKS[j], p))))
                gains[j, :, p] = surprisal[j] - surprisal[k]
    policy = mlp(features[:5].reshape(5 * n, -1), gains.reshape(5 * n, 4), r, False)
    state.update({"q_" + k: v for k, v in policy.items()})
    state["training_gains"] = gains
    state["fixed"] = np.array(5 + surprisal[5:11].mean(1).argmin())
    return state


def ask(state, obs):
    known = np.ones(len(obs))
    selection = np.zeros(len(obs), int)
    masks = []
    scores = []
    answers = []
    for step in range(3):
        x = encode(state, obs, selection, known)
        masks.append(selection.copy())
        answers.append(softmax(forward(state, x, "h_")))
        if step == 2:
            break
        gain = forward(state, x, "q_")
        scores.append(gain)
        pick = np.where(BITS[selection], -np.inf, gain).argmax(1)
        if step == 0:
            selection = 1 + pick
        else:
            selection = np.array(
                [
                    MASKS.index(tuple(sorted((s - 1, p))))
                    for s, p in zip(selection, pick)
                ]
            )
    post = np.stack(answers, 1)
    return dict(
        masks=np.stack(masks, 1),
        scores=np.stack(scores, 1),
        posterior=post,
        forecast=post @ state["raw"],
        log_forecast=post @ state["centers"],
    )


def controls(state, obs, path):
    n = len(obs)
    # Index i xor 1 is the paired twin. No test feedback is visible to the policy.
    other = obs.copy()
    other[:, 1:3] = obs[np.arange(n) ^ 1, 1:3]
    m = path["masks"][:, -1]

    def infer(x, j, flag=1):
        return softmax(forward(state, encode(state, x, j, np.full(n, flag)), "h_"))

    return dict(
        hidden=infer(obs, m, 0),
        swapped=infer(other, m),
        pairs=np.stack([infer(obs, j) for j in range(5, 11)], 1),
        all_open=infer(obs, 11),
    )


def run(rep, emit):
    offset = (rep - 1) * 10000
    for name, start, n in [("train", 81001, 64), ("I", 82001, 32), ("T", 83001, 32)]:
        data = episodes(np.arange(start + offset, start + n + offset), name == "T")
        if name == "train":
            state = training(data, 400 + rep)
            emit(f"{rep}-model", state)
        path = ask(state, observations(data))
        emit(f"{rep}-{name}", {**data, **path})


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=False)

    def save(name, data):
        f = folder / (name + ".npz")
        np.savez_compressed(f, **data)
        print(name, f.stat().st_size, flush=True)

    for i in (1, 2):
        run(i, save)
