"""13C: matched Fourier blocks with and without a learned module as input."""

from pathlib import Path
import json
import argparse
import numpy as np
from agent13 import Graph, rng, solve, Adam
from lab13 import data, SEEDS, orthogonal


def draw(s, family):
    x, y = data(s, family, 1, 224)
    y[96:] = data(s, family, 1, 224, clean=True)[1][96:]
    if family == 5:
        r = rng(s, 131, 1)
        np.testing.assert_array_equal(
            x,
            (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))(
                r.normal(size=(224, 4))
            ),
        )
        r.normal(0, 0.6, (4, 2))
        z = x @ orthogonal(r, 4)
        y += 0.66 * r.choice([-1.0, 1.0], size=2) * np.sin(9 * z[:, :2] * z[:, 2:])
    return x, y


def compare(s, family):
    x, y = draw(s, family)
    graph = Graph().fit(x[:48], y[:48])
    g, _ = graph.branch(3, x[:48], y[:48], rng(s, 150, 0, 3))
    g.fit(x[:72], y[:72])
    h = g.features(x)
    b = x @ orthogonal(rng(s, 154), 4)
    scale = np.sqrt((h[:72, 4:] ** 2).mean(0) / (b[:72] ** 2).mean(0))
    b *= scale
    src = np.stack([h, np.column_stack([0.3 * x, b]), np.column_stack([h[:, :4], b])])
    r = rng(s, 150, 1, 2)
    init = r.normal(0, 1.3, (9, 4))
    init[:4] *= 6
    init[-1] *= 0.4
    weights = []
    curves = []

    def final(hidden):
        c = solve(hidden[:96], y[:96])
        return np.mean((hidden[96:] @ c - y[96:]) ** 2), c

    err = [final(h)[0]]
    for inputs in src:
        w = init.copy()
        q = np.column_stack([inputs, np.ones(len(x))])
        c = solve(np.column_stack([h[:72], np.sin(q[:72] @ w)]), y[:72])
        opt = Adam([w, c], 0.04)
        trace = []
        for _ in range(24):
            p = q[:72] @ w
            u = np.column_stack([h[:72], np.sin(p)])
            e = u @ c - y[:72]
            trace.append(np.mean(e**2))
            d = 2 * e / e.size
            opt.step([q[:72].T @ ((d @ c[-4:].T) * np.cos(p)), u.T @ d])
        all_h = np.column_stack([h, np.sin(q @ w)])
        c = solve(all_h[:72], y[:72])
        mse, c = final(all_h)
        err.append(mse)
        weights.append(np.r_[w.ravel(), c.ravel()])
        curves.append(trace)
    return dict(
        mse=np.array(err),
        weights=np.array(weights),
        module=g.blocks[0][1],
        scale=scale,
        curves=np.array(curves),
    )


def run(seed):
    items = [
        [compare(s, f) for f in (3, 4, 5)] for s in range(seed + 7000, seed + 7096)
    ]
    return {
        k: np.array([[v[k] for v in group] for group in items]) for k in items[0][0]
    }


def stats(x, seed):
    idx = rng(seed, 155).integers(len(x), size=(5000, len(x)))
    out = {}
    for name, s in (
        ("primary", slice(None)),
        ("composed", [0]),
        ("novel", [1]),
        ("nested", [2]),
    ):
        v = x[:, s].mean(1)
        r = dict(mse=v.mean(0).tolist())
        for i, k in [(2, "flat"), (3, "cut")]:
            delta = v[:, i] - v[:, 1]
            r[k] = [
                float(delta.mean()),
                *np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist(),
            ]
        out[name] = r
    if seed in SEEDS:
        out["support"] = all(out["primary"][k][1] > 0 for k in ("flat", "cut"))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    all_err = []
    summary = {}
    for seed in SEEDS:
        values = run(seed)
        path = args.folder / f"depth{seed}.npz"
        if args.verify:
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files) == set(values)
                for k, v in values.items():
                    np.testing.assert_array_equal(z[k], v, strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **values)
        all_err.append(values["mse"])
        summary[seed] = stats(values["mse"], seed)
    summary["pooled"] = stats(np.concatenate(all_err), 13)
    p = args.folder / "summary.json"
    output = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.verify:
        assert p.read_text() == output
    else:
        p.write_text(output)
    print([summary[s]["support"] for s in SEEDS])
