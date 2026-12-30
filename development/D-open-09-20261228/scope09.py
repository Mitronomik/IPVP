"""IPVP-D Open 09. Simulator, frozen forecasts and a causal, sliding forecast archive."""

from pathlib import Path
import sys
import numpy as np

BASE = Path(__file__).resolve().parents[1] / "D-open-08-20261228"
sys.path.append(str(BASE))
from world08 import rng as rng, VALUE  # noqa: E402
from reader08 import play, forward, probe  # noqa: E402
from observer import mlp as mlp  # noqa: E402

FITS = (409001, 419001, 429001)
BRANCH = ("domain", "return", "glitch", "stable", "all", "blind", "xor")
N = 160
T = 312
LAG = 80
START = 160
TIMES = (0, 8, 16, 24, 32, 40, 48)


def base(seed):
    num = (308001, 318001, 328001)[FITS.index(seed)]
    with np.load(BASE / "raw" / f"{num}.npz") as f:
        return {k: f[k] for k in ("mu", "sd", "a", "b", "c", "base")}


def draw(seed):
    r = rng(seed, 90)
    law = r.choice([-1, 1], 16).astype(np.int8)
    cells = r.permutation(16).reshape(4, 4)
    attr = np.empty((16, 2), np.int8)
    attr[cells] = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])[:, None]
    visible = cells[:, :2].reshape(-1)
    hidden = cells[:, 2:].reshape(-1)
    held = np.isin(np.arange(16), hidden)
    change = attr[:, r.integers(2)] == r.integers(2)
    blind = np.isin(
        np.arange(16), np.r_[r.permutation(visible)[:4], r.permutation(hidden)[:4]]
    )
    xor = (attr.sum(1) % 2) == r.integers(2)
    s = int(r.integers(248, 265))
    x = r.integers(16, size=T, dtype=np.int8)
    x[s : s + 48] = np.concatenate([r.permutation(visible) for _ in range(6)])
    u = r.random(T)
    noise = (u < 0.06).astype(np.int8) + (u < 0.15)
    return dict(
        law=law,
        attr=attr,
        held=held,
        change=change,
        blind=blind,
        xor=xor,
        s=s,
        x=x,
        noise=noise,
    )


def panel(seeds):
    worlds = [draw(int(i)) for i in seeds]
    return {k: np.stack([w[k] for w in worlds]) for k in worlds[0]}


def masks(z, route):
    shape = z["change"]
    options = np.stack(
        (
            shape,
            shape,
            np.zeros_like(shape),
            np.zeros_like(shape),
            np.ones_like(shape),
            z["blind"],
            z["xor"],
        ),
        1,
    )
    return options[np.arange(len(shape)), route]


def stream(z, route, stress=False):
    x = z["x"]
    lag = np.arange(T) - z["s"][:, None]
    end = np.where(route == 1, 24, 48)
    flip = (
        np.take_along_axis(masks(z, route), x, axis=1)
        & (lag >= 0)
        & (lag < end[:, None])
    )
    true = np.take_along_axis(z["law"], x, axis=1) * (1 - 2 * flip)
    glitch = (
        (route[:, None] == 2)
        & (lag >= 0)
        & (lag < 8)
        & np.take_along_axis(z["change"], x, axis=1)
    )
    y = true * (1 - 2 * (glitch ^ (z["noise"] > int(not stress))))
    return true.astype(np.int8), y.astype(np.int8)


def truth_at(z, route, t):
    # At t=24 the returning branch is still evaluated on the outgoing law.
    mask = masks(z, route) & ~((route[:, None] == 1) & (t > 24))
    return (z["law"] * (1 - 2 * mask)).astype(np.int8)


def live(model, x, y, attr, s=None):
    points = sorted(set((s[:, None] + TIMES).ravel())) if s is not None else []
    actions, trace, cache = play(model["base"], x, y, attr, points)
    current = []
    for start in range(0, T, 16):
        f, v, _ = [np.stack(col, axis=1) for col in zip(*trace[start : start + 16])]
        p, _ = forward(model, f)
        current.append(np.sum(p * v, axis=-1))
    refs = []
    for t in TIMES if s is not None else ():
        state = tuple(
            np.stack([cache[int(k + t)][j][i] for i, k in enumerate(s)])
            for j in range(5)
        )
        f, v = probe(state, attr)
        p, _ = forward(model, f)
        refs.append((p * v).sum(-1))
    return np.concatenate(current, 1), np.array(refs), actions


def archive(x, current):
    """Return old forecasts for all objects before each step, including the end."""
    n, t = x.shape
    mem = np.zeros((n, t + 1, 16))
    for k in range(LAG, t + 1):
        mem[:, k] = mem[:, k - 1]
        mem[np.arange(n), k, x[:, k - LAG]] = current[:, k - LAG]
    return mem


def local(x, y):
    # Exclusive rolling counts at t. Last 24 only.
    counts = np.zeros((len(x), x.shape[1] + 1, 16), np.int16)
    np.put_along_axis(counts[:, 1:], x[:, :, None], y[:, :, None], axis=-1)
    np.cumsum(counts, axis=1, out=counts)
    counts[:, 24:] = counts[:, 24:] - counts[:, :-24]
    return VALUE[np.clip(counts, -4, 4) + 4]


def observed_delta(k, recent, y):
    return ((k - y) ** 2 - (recent - y) ** 2) * 0.25
