"""An outcome-trained reader over the live D0 controller, lagged tables and local estimates."""

import numpy as np
from world08 import Bank, VALUE, Adam, rng
from streams import tape

LAG = 48


def gather(tables, x):
    return np.take_along_axis(tables, x[:, None, None], axis=2)[:, :, 0]


def candidates(past, live, h16, h32):
    return np.concatenate(
        [
            past,
            live[:, None],
            np.clip(h16, -4, 4)[:, None],
            np.clip(h32, -4, 4)[:, None],
        ],
        axis=1,
    )


def features(tables, feat, x, h8, h16, h32):
    n = len(x)
    idx = np.arange(n)
    v = VALUE[gather(tables, x) + 4]
    sign = np.sign(tables)
    match = feat == feat[idx, x, None, :]
    rows = [np.abs(v), np.count_nonzero(sign, axis=2) / 16]
    for j in (4, 5, 6):
        rows.append(np.broadcast_to(np.arange(7) == j, (n, 7)))
    # Evidence for current case, across all cases, and along each possible partition.
    for h, k in [(h8, 8), (h16, 16), (h32, 32)]:
        evidence = h[idx, x, None]
        rows.extend([np.sign(v) * evidence, np.broadcast_to(np.abs(evidence), (n, 7))])
        rows.append(np.einsum("nik,nk->ni", sign, h) / k)
        for group in match.transpose(2, 0, 1):
            rows.append(np.einsum("nik,nk->ni", sign, h * group) / k)
    return np.stack(rows, 2), v


def play(w, x, y, feat, probes=(), sample=None):
    """No phase or score enters Bank or features. Probe reads never call observe."""
    n, tmax = x.shape
    xx, yy, h6, h16, h12, h32 = tape(x, y)
    m = Bank(n)
    archive = np.zeros((LAG + 1, n, 4, 16), np.int8)
    actions = np.empty((n, tmax), np.uint8)
    h8 = np.zeros((n, 16), np.int8)
    idx = np.arange(n)
    trace = []
    cache = {}
    for t in range(tmax + 1):
        archive[t % (LAG + 1)] = m.tables
        past = archive[(t - LAG) % (LAG + 1)]
        if t == tmax:
            final = tape(
                np.column_stack([x, np.zeros(n, dtype=x.dtype)]),
                np.column_stack([y, np.zeros(n, dtype=y.dtype)]),
            )
            a, b, c, d = (q[-1] for q in final[2:])
        else:
            a, b, c, d = h6[t], h16[t], h12[t], h32[t]
        choice = m.choose(w, a, b, c)
        live = m.tables[idx, m.active]
        if t in probes:
            cache[t] = tuple(arr.copy() for arr in (past, live, h8, b, d))
        if t == tmax:
            break
        actions[:, t] = choice
        if sample is None or t in sample:
            z, v = features(candidates(past, live, b, d), feat, xx[t], h8, b, d)
            trace.append((z, v, yy[t]))
        m.observe(xx[t], yy[t], t)
        h8[idx, xx[t]] += yy[t]
        if t >= 8:
            h8[idx, xx[t - 8]] -= yy[t - 8]
    return actions, trace, cache


def probe(cache, feat):
    past, live, h8, b, d = cache
    tables = candidates(past, live, b, d)
    f, v = zip(
        *(features(tables, feat, np.full(len(feat), j), h8, b, d) for j in range(16))
    )
    return np.stack(f, 1), np.stack(v, 1)


def softmax(u):
    v = np.exp(u - u.max(-1, keepdims=True))
    return v / v.sum(-1, keepdims=True)


def forward(s, f, block=False):
    x = (f - s["mu"]) / s["sd"]
    h = np.tanh(x @ s["a"] + s["b"])
    logits = h @ s["c"]
    if block:
        logits[..., :4] = -np.inf
    return softmax(logits), h


def learn(seed, trace):
    r = rng(seed, 82)
    f, v, y = [np.concatenate(col) for col in zip(*trace)]
    mu = f.mean((0, 1))
    sd = np.maximum(0.08, f.std((0, 1)))
    a = r.normal(0, len(mu) ** -0.5, (len(mu), 32))
    b = np.zeros(32)
    c = r.normal(0, 32**-0.5, 32)
    opt = Adam([a, b, c], 0.005)
    s = dict(mu=mu, sd=sd, a=a, b=b, c=c)
    snapshots = [np.r_[a.ravel(), b, c]]
    loss = []
    for step in range(2000):
        i = r.integers(len(f), size=256)
        p, h = forward(s, f[i])
        pred = (p * v[i]).sum(1)
        # Negative log likelihood of the actually observed binary outcome.
        den = 1 + y[i] * pred
        loss.append(-np.log(0.5 * den).mean())
        g = (-y[i] / den)[:, None] * p * (v[i] - pred[:, None]) / len(i)
        dh = g[:, :, None] * c * (1 - h * h)
        da = ((f[i] - mu) / sd).reshape(-1, len(mu)).T @ dh.reshape(-1, 32)
        opt.step([da, dh.sum((0, 1)), (h * g[:, :, None]).sum((0, 1))])
        if (step + 1) % 100 == 0:
            snapshots.append(np.r_[a.ravel(), b, c])
    return dict(**s, loss=np.array(loss), snapshots=np.stack(snapshots))
