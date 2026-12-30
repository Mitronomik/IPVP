"""Two learned decisions. Fitness uses only purchased results and charges."""

import sys
from pathlib import Path
import numpy as np

PREV = Path(__file__).resolve().parents[1] / "D-open-31-20261229"
sys.path.append(str(PREV))
from agent31 import rng  # noqa: E402

H, WINDOW = 8, 3
D = 5 + 3 * WINDOW + 2
WIDTH = (D + 1) * H + (H + 1) * 2
GEN, POP, WORLDS, T = 24, 40, 48, 40


def decode(w):
    a, b, c, d = np.split(w, [D * H, (D + 1) * H, (D + 3) * H], axis=-1)
    return a.reshape(*w.shape[:-1], D, H), b, c.reshape(*w.shape[:-1], H, 2), d


def forward(w, x):
    a, b, c, d = w
    return np.tanh(x @ a + b[..., None, :]) @ c + d[..., None, :]


def context(p, g, value, cost, fee):
    scale = g + 0.001
    return np.stack(
        (
            2 * p - 0.5,
            2 * value / scale - 0.5,
            np.minimum(2, cost / scale),
            np.minimum(2, fee / scale),
            np.log1p(10 * g) - 1,
        ),
        axis=-1,
    )


def expose(x, err, kind):
    # Three latest observations: signed error, type (+1 test, -1 action), age.
    h = x[..., 5:-2]
    h[..., 3:] = h[..., :-3].copy()
    h[..., 0] = 2 * err - 1
    h[..., 1] = kind
    h[..., 2] = 0


def age(x, dt):
    h = x[..., 7:-2:3]
    h[:] = np.minimum(1, h + dt / 32) * (x[..., 6:-2:3] != 0)


def fitness(seed, i, w):
    r = rng(seed, 321, i)
    shape = (T, WORLDS)
    # Independent resource offers, one offer per random number of ordinary steps.
    dt = r.integers(1, 11, shape)
    bad = (np.cumsum(r.random(shape) < 0.075, axis=0) % 2).astype(bool)
    bad ^= r.random(WORLDS) < 0.3
    err = np.where(bad, r.choice([0.5, 0.75], (1, WORLDS)), 0.015)
    wrong = r.random(shape) < err
    test = r.binomial(4, err) / 4
    p = r.choice([0.1, 0.25, 0.49], shape, p=[0.15, 0.2, 0.65])
    g = r.uniform(0.09, 0.55, shape)
    price = r.choice([1, 5, 20], shape, p=[0.55, 0.35, 0.10])
    unit = r.uniform(0.008, 0.028, shape)
    cost = np.minimum(price * unit, g * (p - 0.025))
    fee = r.choice([1, 1, 1, 3], shape) * unit
    base = context(p, g, g * (p - 0.015), cost, fee)
    benefit = g * ((r.random(shape) < p).astype(float) - wrong) - cost
    x = np.zeros((POP, WORLDS, D))
    sums = np.zeros((POP, 3))
    model = decode(w)
    for t in range(T):
        x[..., :5] = base[t]
        age(x, dt[t, :, None])
        x[..., -2:] = 0
        check = forward(model, x)[..., 0] > 0
        x[..., -2] = check
        x[..., -1] = np.where(check, 2 * test[t] - 1, 0.0)
        buy = forward(model, x)[..., 1] > 0
        sums[:, 0] += (buy * benefit[t] - check * fee[t]).mean(1)
        sums[:, 1] += check.mean(1)
        sums[:, 2] += buy.mean(1)
        for mask, obs, kind in ((check, test[t], 1), (buy, wrong[t].astype(float), -1)):
            y = x.copy()
            expose(y, obs, kind)
            np.copyto(x, y, where=mask[..., None])
    return sums / T


def train(seed):
    r = rng(seed, 322)
    mu = np.zeros(WIDTH)
    sd = np.full(WIDTH, 0.45)
    track = []
    for i in range(GEN):
        noise = r.normal(size=(POP, WIDTH))
        w = mu + sd * noise
        scores = fitness(seed, i, w)
        order = np.argsort(-scores[:, 0], kind="stable")
        # Six best, then four from different behavioural bins. No expert weights.
        elite = list(order[:6])
        cells = (scores[:, 1:] * 6).astype(int)
        seen = {tuple(cells[j]) for j in elite}
        for j in order[6:]:
            cell = tuple(cells[j])
            if cell not in seen:
                elite.append(j)
                seen.add(cell)
            if len(elite) == 10:
                break
        elite += [j for j in order if j not in elite][: 10 - len(elite)]
        track.append((mu, sd, scores, elite))
        mu = 0.25 * mu + 0.75 * w[elite].mean(0)
        sd = np.maximum(0.055, 0.25 * sd + 0.75 * w[elite].std(0))
    return dict(
        zip(
            ("mean", "sd", "scores", "elite"), map(np.asarray, zip(*track)), strict=True
        ),
        actor=w[order[0]],
    )
