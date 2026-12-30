"""Neural confidence and value of information. No input for source type or true current outcome."""

from pathlib import Path
import sys
import numpy as np
from sources import rng

sys.path.append(str(Path(__file__).resolve().parents[1] / "D-open-04-20261228"))
from observer import mlp, forward, softmax

PRICE = 0.01
PAIRS = [(a, b) for a in range(1, 6) for b in range(1, 6) if a != b]
ACTIONS = np.array([(0, 0)] + [(a, 0) for a in range(1, 6)] + PAIRS)
INDEX = np.full((6, 6), -1)
for j, (a, b) in enumerate(ACTIONS):
    INDEX[a, b] = j


def memory(reports, past, ablate=False):
    windows = [slice(0, 36), slice(36, 48)]
    marg = np.stack([(reports[:, w] != past[:, w, None]).mean(1) for w in windows], -1)
    pair = np.stack(
        [(reports[:, w, :, None] != reports[:, w, None, :]).mean(1) for w in windows],
        -1,
    )
    if ablate:
        pair.fill(0.0)
    return marg, pair


def row(mem, reports, a, b, candidate=False):
    # 0 in a or b means no purchase. A candidate's current reading is never used.
    m, p = mem
    i = np.arange(len(reports))
    a = np.broadcast_to(a, i.shape)
    b = np.broadcast_to(b, i.shape)
    first = a > 0
    second = b > 0
    features = [
        m[:, 0],
        m[i, a] * first[:, None],
        m[i, b] * second[:, None],
        p[i, 0, a],
        p[i, 0, b],
        p[i, a, b] * first[:, None],
        first,
        second,
        first & (reports[i, a] != reports[:, 0]),
    ]
    if not candidate:
        features.append(second & (reports[i, b] != reports[:, 0]))
    return np.column_stack(features).astype(float)


def scale(s, prefix, x):
    return (x - s[prefix + "mean"]) / s[prefix + "std"]


def learn(s, prefix, x, y, r, classify=False):
    s[prefix + "mean"] = x.mean(0)
    s[prefix + "std"] = np.maximum(x.std(0), 0.08)
    model = mlp(scale(s, prefix, x), y, r, classify)
    s.update({prefix + k: v for k, v in model.items()})


def network(s, prefix, x):
    return forward(s, scale(s, prefix, x), prefix)


def belief(s, mem, reports, a, b):
    return softmax(network(s, "p_", row(mem, reports, a, b)))[:, 1]


def policy_values(s, mem, reports, a):
    # a is either the first chosen check or zero at the start.
    key = "v_" if np.all(a == 0) else "w_"
    opts = [network(s, key, row(mem, reports, a, k, True))[:, 0] for k in range(1, 6)]
    return np.stack(opts, 1)


def path(s, mem, reports):
    n = len(reports)
    i = np.arange(n)
    p0 = belief(s, mem, reports, 0, 0)
    g = policy_values(s, mem, reports, 0)
    a = g.argmax(1) + 1
    p1 = belief(s, mem, reports, a, 0)
    h = policy_values(s, mem, reports, a)
    h[i, a - 1] = -2.0
    b = h.argmax(1) + 1
    p2 = belief(s, mem, reports, a, b)
    count = (g.max(1) > PRICE).astype(int) * (1 + (h.max(1) > PRICE).astype(int))
    return dict(p=np.column_stack([p0, p1, p2]), a=a, b=b, g=g, h=h, count=count)


def fit_policy(hist, reports, observed, seed, ablate=False):
    # Only training episodes include the endpoint in the learner.
    s = {"ablate": np.array(ablate)}
    r = rng(seed)
    mem = memory(hist, observed[:, :48], ablate)
    y = (reports[:, 0] == observed[:, 48]).astype(int)
    targets = np.eye(2)[y]
    # Balanced stages, all ordered pairs represented.
    schedule = [(0, 0)] * 20 + [(a, 0) for a in range(1, 6)] * 4 + PAIRS
    x = np.vstack([row(mem, reports, a, b) for a, b in schedule])
    learn(s, "p_", x, np.tile(targets, (len(schedule), 1)), r, True)
    del x
    loss = np.stack([(belief(s, mem, reports, a, b) - y) ** 2 for a, b in ACTIONS])
    gain = np.stack([loss[a] - loss[INDEX[a, b]] for a, b in PAIRS])
    x = np.vstack([row(mem, reports, a, b, True) for a, b in PAIRS])
    learn(s, "w_", x, gain.reshape(-1, 1), r)
    continuation = []
    for a in range(1, 6):
        h = policy_values(s, mem, reports, a)
        h[:, a - 1] = -2.0
        continuation.append(loss[0] - loss[a] + np.maximum(0.0, h.max(1) - PRICE))
    x = np.vstack([row(mem, reports, 0, b, True) for b in range(1, 6)])
    learn(s, "v_", x, np.stack(continuation).reshape(-1, 1), r)
    return s
