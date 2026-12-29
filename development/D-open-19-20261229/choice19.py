"""19D. Short independent search decisions. Only selected feedback reaches each learner."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import numpy as np
from agent19 import OPS, Chain, draw_word, execute, rng, screen, solve
from world19 import SEEDS, laws, mean, unit
from transfer19 import menus

ACTIONS = ("stop", "recall3", "recall6", "edit3", "edit6", "new3", "new6")
COUNT = np.array([0, 3, 6, 3, 6, 3, 6])
KINDS = ("return", "edited", "new", "noise")
TRAIN = 80


def edit(r, w):
    return w[:-1] + r.choice(list(OPS.replace(w[-1], "")))


def diagnostic(x, y):
    # No law labels, simulator targets, candidate scores or hidden boundaries.
    def assoc(z):
        return np.linalg.norm(z.T @ y / len(y), axis=1).max()

    delta = ((x[:, None] - x[None]) ** 2).sum(2)
    np.fill_diagonal(delta, np.inf)
    close = (y * y[delta.argmin(1)]).mean()
    return np.array(
        [
            assoc(x),
            assoc(x * x - 1 / 3),
            assoc(x * np.roll(x, 1, 1)),
            close,
            np.linalg.norm(y.mean(0)),
            np.abs(y).mean(),
            np.linalg.eigvalsh(y.T @ y / len(y))[0],
            max(np.mean(y[i[:-1]] * y[i[1:]]) for i in x.argsort(0).T),
            np.linalg.norm(y, axis=1).std(),
            np.mean(y**4),
            np.mean(np.abs(y[:, 0] * y[:, 1])),
        ]
    )


class Choice:
    def __init__(self, seed, blind):
        self.hidden = rng(seed, 431).normal(0, 0.65, (13, 24))
        self.w = np.zeros((7, 24))
        self.inv = np.tile(np.eye(24) * 2, (7, 1, 1))
        self.blind = blind

    def choose(self, features, fee, probe):
        self.z = np.tanh(
            np.r_[1, fee * 15, features * (0 if self.blind else 2)] @ self.hidden
        )
        value = self.w @ self.z - COUNT * fee
        self.action = int(value.argmax()) if probe < 0 else probe
        return self.action

    def feedback(self, gain):
        j = self.action
        h = self.inv[j] @ self.z
        k = h / (1 + self.z @ h)
        self.w[j] += k * (gain - self.w[j] @ self.z)
        self.inv[j] -= np.outer(k, h)


def task(r, base, own, kind):
    word = r.choice(base)
    if kind == 1:
        word = edit(r, word)
    if kind == 2:
        word = draw_word(r, int(r.integers(2, 4)))
    axis = int(r.integers(4))
    x = r.uniform(-1, 1, (176, 4))
    mat = np.stack(
        [unit(r, 2) * (0.45 if j < len(word) - 1 else 1.0) for j in range(len(word))]
    )
    target = mean(x, word, axis, r.normal(0, 0.27, (4, 2)), mat)
    if kind == 3:
        target[:] = 0
    y = target[:48] + r.normal(0, 0.7 if kind == 3 else 0.06, (48, 2))
    scale = np.sqrt(0.5 / np.mean(y[:32] ** 2))
    y *= scale
    target *= scale
    assert abs(np.mean(y[:32] ** 2) - 0.5) < 1e-12
    menus = [own, [edit(r, w) for w in own], [draw_word(r, len(w)) for w in own]]
    return x, y, target, menus, word, axis


def outcomes(x, y, target, options):
    # Evaluator computes all arms once. Scores are unavailable to choose().
    scores = screen(
        x[:32], y[:32], list(dict.fromkeys(w for seq in options for w in seq))
    )
    predictions = [np.zeros_like(target[32:])]
    for seq in options:
        for n in (3, 6):
            w = min(seq[:n], key=lambda k: scores[k][0])
            axis = scores[w][1]
            g = Chain(w, axis, solve(execute(x[:32], w, axis), y[:32]))
            predictions.append(g.predict(x[32:]))
    pred = np.stack(predictions)
    err = ((pred[:, :16] - y[32:]) ** 2).mean((1, 2))
    test = ((pred[:, 16:] - target[48:]) ** 2).mean((1, 2))
    return err[0] - err, test


def life(seed, base, own):
    assert len(own) == 6
    agents = [Choice(seed, b) for b in (False, True)]
    rows = []
    for block in range(15):
        for j, k in enumerate(rng(seed, 432, block).permutation(8)):
            t = 8 * block + j
            kind = int(k % 4)
            fee = 0.005 if k < 4 else 0.06
            x, y, target, options, word, axis = task(rng(seed, 433, t), base, own, kind)
            f = diagnostic(x[:32], y[:32])
            r = rng(seed, 434, t)
            probe = int(r.integers(7)) if t < TRAIN and r.random() < 0.25 else -1
            actions = [a.choose(f, fee, probe) for a in agents]
            gain, test = outcomes(x, y, target, options)
            if t < TRAIN:
                for a, p in zip(agents, actions):
                    a.feedback(gain[p])
            rows.append(
                dict(
                    kind=kind,
                    fee=fee,
                    features=f,
                    probe=probe,
                    action=actions,
                    gain=gain,
                    test=test,
                    words=options,
                    law=word,
                    axis=axis,
                    weights=np.stack([a.w for a in agents]),
                )
            )
    return {
        **{k: np.asarray([row[k] for row in rows]) for k in rows[0]},
        "hidden": agents[0].hidden,
        "inv": np.stack([a.inv for a in agents]),
    }


def run(folder, s, verify):
    lives = [
        life(s + 1700 + i, laws(s + 100 + i), m[0]) for i, m in enumerate(menus(s))
    ]
    z = {k: np.stack([v[k] for v in lives]) for k in lives[0]}
    path = folder / f"choice{s}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(z) == set(f.files)
            for k, v in z.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **z)
    print(path, len(z), flush=True)


def stats(v, s):
    kind, fee, action, test = [
        v[k][:, TRAIN:] for k in ("kind", "fee", "action", "test")
    ]
    assert np.all(v["weights"][:, TRAIN:] == v["weights"][:, TRAIN - 1 : TRAIN])
    assert np.all(v["probe"][:, TRAIN:] == -1)
    assert np.all(test[kind == 3, 0] == 0)
    cost = fee[:, :, None] * COUNT
    loss = test + cost
    bylife = loss.mean(1)
    idx = rng(s, 435).integers(len(kind), size=(5000, len(kind)))
    fixed = bylife.mean(0)
    out = dict(fixed=dict(zip(ACTIONS, fixed.tolist())), best=ACTIONS[fixed.argmin()])
    values = []
    for j, key in enumerate(("learned", "price")):
        a = action[:, :, j]
        err, paid = [
            np.take_along_axis(q, a[:, :, None], axis=-1)[:, :, 0] for q in (test, cost)
        ]
        values.append((err + paid).mean(1))
        out[key] = dict(
            mse=float(err.mean()),
            charge=float(paid.mean()),
            loss=float(values[-1].mean()),
            stop_noise=float((a[kind == 3] == 0).mean()),
            search_return=float((a[kind == 0] != 0).mean()),
            choices={
                which: {
                    name: np.bincount(
                        a[(kind == k) & (fee == rate)], minlength=7
                    ).tolist()
                    for k, name in enumerate(KINDS)
                }
                for which, rate in (("cheap", 0.005), ("expensive", 0.06))
            },
        )
    ok = True
    for name, base, boot in (
        ("vs_fixed", fixed.min(), bylife[idx].mean(1).min(1)),
        ("vs_price", values[1].mean(), values[1][idx].mean(1)),
    ):
        diff = base - values[0].mean()
        ci = np.quantile(boot - values[0][idx].mean(1), [0.025, 0.975])
        out[name] = dict(relative=float(diff / base), gain=[float(diff), *ci.tolist()])
        ok = ok and diff / base >= 0.05 and ci[0] > 0
    out["passes"] = bool(
        ok
        and out["learned"]["stop_noise"] >= 0.5
        and out["learned"]["search_return"] >= 0.5
    )
    return out


def report(folder=Path("choice")):
    out = {}
    allrows = []
    for s in SEEDS:
        with np.load(folder / f"choice{s}.npz") as f:
            v = {k: f[k] for k in ("kind", "fee", "action", "test", "weights", "probe")}
        out[s] = stats(v, s)
        allrows.append(v)
    out["pooled"] = stats({k: np.concatenate([a[k] for a in allrows]) for k in v}, 19)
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
        assert text == path.read_text()
    else:
        path.write_text(text)
