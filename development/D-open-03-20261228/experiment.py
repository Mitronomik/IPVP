"""IPVP-D Open 03. Outcome-trained diagnostic controller. No cause labels in fitting."""

import sys
import hashlib
from pathlib import Path
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-20261228"))
from engine import RNN, rng

PRICES = np.array([0.0, 0.004, 0.012, 0.022])
OPERATIONS = ("replay", "supplement", "replace", "expand")
VIEWS = ("signal", "archive", "fresh", "full")


# Ground truth is used in the generator and the external analysis only.
def orthogonal(r, n):
    q, t = np.linalg.qr(r.normal(size=(n, n)))
    return q * np.sign(np.diag(t))


def make_quad(seed, transfer=False):
    r = rng(seed, 17)
    q = orthogonal(r, 4)
    u, v = orthogonal(r, 2)
    beta = r.choice([-1.0, 1.0]) * r.uniform(0.65, 1.25)
    gamma = r.uniform(0.65, 1.15)
    if transfer:
        v = r.choice([-1.0, 1.0]) * u
    scale = 1.45 if transfer else 1.0
    sigma = 0.07 if transfer else 0.02
    if isinstance(transfer, tuple):  # Open 03B only, same collinear response as T
        scale, sigma = transfer

    def draw(n, past=False, clean=False):
        z = r.uniform(-scale, scale, size=(n, 4))
        noise = r.normal(0, 0 if clean else sigma, (n, 2))
        xs = []
        ys = []
        for mechanism in ("M", "D", "S", "A"):
            zz = z.copy()
            if past and mechanism == "D":
                zz[:, 1] = 0.0
            a, b, c, _ = zz.T
            h = a if past and mechanism == "S" else a + beta * b
            y = np.tanh(h[:, None]) * u
            if mechanism == "A":
                y += gamma * np.tanh(c[:, None]) * v
            xs.append(zz @ q)
            ys.append(y + noise)
        return np.stack(xs), np.stack(ys)

    # Exact shared alert, including in the architecture world (c = 0).
    alert = (np.tile(q[1], (4, 1, 1)), np.tile(np.tanh(beta) * u, (4, 1, 1)))
    old = draw(36, True)
    now = draw(36)
    future = draw(96)
    exam = draw(256, clean=True)
    net = RNN.new(1, rng(seed, 18))
    net.A[0] = q[0]
    net.B.fill(0.0)
    net.C[:, 0] = u
    wide = net.grow(1, rng(seed, 19))
    return alert, old, now, future, exam, net, wide


def dataset(seeds, transfer):
    worlds = [make_quad(int(s), transfer) for s in seeds]
    samples = [
        tuple(np.concatenate([w[i][j] for w in worlds]) for j in (0, 1))
        for i in range(5)
    ]
    weights = [
        tuple(
            np.repeat(np.stack([w[i].arrays()[j] for w in worlds]), 4, axis=0)
            for j in range(5)
        )
        for i in (5, 6)
    ]
    return samples, weights


def trans(x):
    return np.swapaxes(x, -2, -1)


def predict(w, x):
    a, _, c, b, d = w
    h = np.tanh(x @ trans(a) + b[:, None, :])
    return h @ trans(c) + d[:, None, :], h


def gradients(w, x, y):
    # Vectorized equivalent of D0 RNN.grad on independent, one-step trials.
    p, h = predict(w, x)
    e = (p - y) / x.shape[1]
    dz = (e @ w[2]) * (1.0 - h * h)
    return (trans(dz) @ x, np.zeros_like(w[1]), trans(e) @ h, dz.sum(1), e.sum(1))


class Adam:
    def __init__(self, w, lr):
        self.w = w
        self.lr = lr
        self.m = [np.zeros_like(p) for p in w]
        self.v = [np.zeros_like(p) for p in w]
        self.t = 0

    def step(self, grad):
        self.t += 1
        for p, m, v, g in zip(self.w, self.m, self.v, grad):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= (
                self.lr
                * (m / (1 - 0.9**self.t))
                / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)
            )


def mse(p, y):
    return np.mean((p - y) ** 2, axis=(1, 2))


def fit(w, d, steps):
    opt = Adam(tuple(p.copy() for p in w), 0.05)
    trace = []
    for i in range(steps):
        if i % 10 == 0:
            trace.append(mse(predict(opt.w, d[0])[0], d[1]))
        opt.step(gradients(opt.w, *d))
    trace.append(mse(predict(opt.w, d[0])[0], d[1]))
    return opt.w, np.stack(trace, axis=1)


def features(models, views):
    # Axis 0 is independent throughout. A masked view never uses a hidden probe.
    pred = [[predict(w, x)[0] for x, y in views] for w in models]
    losses = np.stack(
        [np.stack([mse(p, y) for p, (_, y) in zip(row, views)], 1) for row in pred], 1
    )
    disagreement = np.stack(
        [np.stack([mse(p, base) for p, base in zip(row, pred[0])], 1) for row in pred],
        1,
    )
    matrix = np.stack([losses, disagreement], axis=-1)
    out = []
    # Columns: alert, old validation, current validation.
    for rows, cols in [
        ([0], [0]),
        ([0, 1], [0, 1]),
        ([0, 3], [0, 2]),
        (range(5), range(3)),
    ]:
        mask = np.zeros(matrix.shape[1:])
        mask[np.ix_(rows, cols)] = 1
        signal = mask * np.log1p(matrix / 0.001)
        out.append(
            np.column_stack(
                [
                    signal.reshape(len(matrix), -1),
                    np.broadcast_to([int(1 in cols), int(2 in cols)], (len(matrix), 2)),
                ]
            )
        )
    return np.stack(out, 1), losses


def trial(seeds, transfer=False):
    (alert, old, now, future, exam), (net, wide) = dataset(seeds, transfer)

    def mix(left, r):
        return tuple(np.concatenate((a[:, :24], b[:, :24]), 1) for a, b in zip(left, r))

    models = [net]
    log = {"seeds": np.array(seeds), "transfer": np.array(transfer)}
    for name, w, d, t in zip(
        OPERATIONS,
        [net, net, net, wide],
        [mix(old, old), mix(old, now), mix(now, now), mix(old, now)],
        [160, 160, 160, 70],
    ):
        q, trace = fit(w, d, t)
        models.append(q)
        log[name + "_trace"] = trace
    for name, w in zip(("start", *OPERATIONS), models):
        log[name + "_weights"] = np.column_stack([p.reshape(len(p), -1) for p in w])
    views = [alert, tuple(v[:, 24:] for v in old), tuple(v[:, 24:] for v in now)]
    log["features"], log["local"] = features(models, views)
    # Post-intervention targets. Neither exam nor future enters features.
    for name, d in [("future", future), ("exam", exam)]:
        log[name] = np.stack([mse(predict(w, d[0])[0], d[1]) for w in models], 1)
    centered = exam[1] - exam[1].mean(1, keepdims=True)
    log["rank_floor"] = (
        np.linalg.eigvalsh(trans(centered) @ centered / exam[0].shape[1])[:, 0] / 2
    )
    for name, d in zip(
        ("alert", "old", "now", "future", "exam"), [alert, old, now, future, exam]
    ):
        log[name + "_digest"] = np.array(
            [hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest() for a, b in zip(*d)]
        )
    return log


def softmax(z):
    p = np.exp(z - z.max(axis=-1, keepdims=True))
    return p / p.sum(axis=-1, keepdims=True)


def learn(x, future, seed, prices=PRICES):
    """Learn which intervention worked on past episodes from subsequent observations."""
    r = rng(seed)
    mean = x.mean(axis=(0, 1))
    std = np.maximum(x.std(axis=(0, 1)), 0.1)
    z = ((x - mean) / std).reshape(-1, x.shape[-1])
    winner = np.argmin(future[:, 1:] + prices, axis=1)
    y = np.eye(4)[np.repeat(winner, x.shape[1])]
    w = r.normal(0, 1 / np.sqrt(z.shape[1]), (z.shape[1], 32))
    b = np.zeros(32)
    v = r.normal(0, 1 / np.sqrt(32), (32, 4))
    c = np.zeros(4)
    opt = Adam([w, b, v, c], 0.01)
    trace = []
    checkpoints = []
    for i in range(500):
        h = np.tanh(z @ w + b)
        p = softmax(h @ v + c)
        trace.append(-np.sum(y * np.log(np.maximum(p, 1e-16))) / len(y))
        e = (p - y) / len(y)
        g = (e @ v.T) * (1 - h * h)
        opt.step([z.T @ g, g.sum(0), h.T @ e, e.sum(0)])
        if (i + 1) % 50 == 0:
            checkpoints.append(np.concatenate([a.ravel() for a in opt.w]))
    return dict(
        mean=mean,
        std=std,
        w=w,
        b=b,
        v=v,
        c=c,
        train_loss=np.array(trace),
        winner=winner,
        snapshots=np.stack(checkpoints),
    )


def infer(state, x):
    z = (x - state["mean"]) / state["std"]
    return softmax(np.tanh(z @ state["w"] + state["b"]) @ state["v"] + state["c"])


def decide(prob):
    # Only the archive prediction can suppress a request.
    ask = prob[:, 1, 0] < 0.8
    active = np.where(ask[:, None], prob[:, 3], prob[:, 1])
    return ask, active


def reload_model(log, name, i):
    a = log[name + "_weights"][i]
    m = RNN.new(2 if name == "expand" else 1, rng(0))
    offset = 0
    for z in m.arrays():
        z[:] = a[offset : offset + z.size].reshape(z.shape)
        offset += z.size
    assert offset == len(a)
    return m


def run(rep, output):
    k = (rep - 1) * 10000
    state = None
    for panel, start, n in [("train", 51001, 96), ("I", 52001, 32), ("T", 53001, 32)]:
        log = trial(np.arange(start + k, start + k + n), panel == "T")
        if panel == "train":
            state = learn(log["features"], log["future"], 800 + rep)
            output("controller", state)
        prob = infer(state, log["features"])
        ask, active = decide(prob)
        log.update(prob=prob, ask=ask, active=active)
        output(panel, log)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=False)
    for rep in [1, 2]:

        def save(panel, log):
            f = dest / f"{rep}-{panel}.npz"
            np.savez_compressed(f, **log)
            print(f.name, f.stat().st_size, flush=True)

        run(rep, save)
