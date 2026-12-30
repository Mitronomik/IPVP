"""Reconstruct forecasts from archived structures and validate decision causality."""

import csv
import io
import sys
import json
from pathlib import Path
from argparse import ArgumentParser
import numpy as np
from agent21 import Agent, PREV, Memory, Graph
from agent20 import BASE, solve, execute
from measure21 import lives, values, report, masks
from run21 import MODES, GROUPS
from world21 import World, SEEDS

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def reconstruct(world, words, r):
    np.testing.assert_array_equal(world.cuts, r["cuts"])
    np.testing.assert_array_equal(r["choices"][:, 4], r["score"].argmax(1))
    np.testing.assert_array_equal(r["choices"][:, 5], r["audit"].argmin(1))
    np.testing.assert_array_equal(r["choices"][:, 6], r["control"].argmax(1))
    assert np.isfinite(r["mse"]).all()
    assert len(r["span"]) == len(list(world.windows()))
    result = []
    for q, (start, end, j) in enumerate(world.windows()):
        assert (r["span"][q, :3] == [start, end, j]).all()
        x = world.x[start - 60 : start - 12]
        y = world.y[start - 60 : start - 12]
        errors = []
        for a, k in enumerate(r["keys"][q]):
            keys = [(words[i], int(h)) for i, h in k if i >= 0]
            assert all(a and i in r["ids"][q, a - 1] for i, h in k if i >= 0)
            design = np.column_stack(
                [BASE.features(x)] + [execute(x, w, h)[:, 4:] for w, h in keys]
            )
            g = Graph(tuple(keys), solve(design, y))
            pred = g.predict(world.x[start - 12 : end])
            errors.append(
                [
                    ((pred[:12] - world.y[start - 12 : start]) ** 2).mean(),
                    ((pred[12:] - world.y[start:end]) ** 2).mean(),
                    ((pred[12:] - world.target[start:end]) ** 2).mean(),
                ]
            )
        result.append(errors)
    np.testing.assert_allclose(
        result,
        np.stack([r["audit"], r["loss"], r["mse"]], axis=2),
        atol=1.0e-12,
        rtol=1.0e-10,
    )


def session():
    a = Agent.saved()
    w = World(a.clock, a.words)
    b = None
    clean = lives(Path("raw"), SEEDS[0], "clean")[0]
    preds = []
    for t, (x, y) in enumerate(zip(w.x, w.y)):
        if t == 503:
            state = json.dumps(a.state(), allow_nan=False, indent=2) + "\n"
            b = Agent.load(json.loads(state))
        p = a.predict(x)
        preds.append(p)
        if b:
            np.testing.assert_array_equal(p, b.predict(x))
            b.observe(x, y)
        a.observe(x, y)
    assert a.state() == b.state()
    forecasts = np.array(preds)
    err = [np.mean((forecasts[t:e] - w.target[t:e]) ** 2) for t, e, j in w.windows()]
    np.testing.assert_allclose(err, values(clean)[:, 4], atol=1.0e-12)
    return state


def audit():
    assert report() == Path("summary.json").read_text()
    out = io.StringIO()
    wr = csv.writer(out, lineterminator="\n")
    wr.writerow(["mode", "seed", "steps", "decisions", *GROUPS, *masks_header()])
    count = 0
    for s in SEEDS:
        data = {m: lives(Path("raw"), s, m) for m in MODES}
        for i in range(10):
            words = Memory.saved(s - 100000, i).words
            f, c = data["fault"][i], data["clean"][i]
            np.testing.assert_array_equal(
                f["span"][:, [0, 1, 2, 3, 5]], c["span"][:, [0, 1, 2, 3, 5]]
            )
            for key in ("audit", "mse", "loss", "keys"):
                np.testing.assert_array_equal(
                    f[key][:, [0, 1, 3]], c[key][:, [0, 1, 3]]
                )
            for key in ("choices", "score", "control", "mse"):
                same = f["span"][:, 4] == 0
                np.testing.assert_array_equal(f[key][same], c[key][same])
            for mode in MODES:
                r = data[mode][i]
                seed = s + i + (100 if mode == "train" else 500)
                w = World(seed, words, mode == "train")
                reconstruct(w, words, r)
                count += len(r["span"])
                dur = r["span"][:, 1] - r["span"][:, 0]
                wr.writerow(
                    [
                        mode,
                        seed,
                        dur.sum(),
                        len(dur),
                        *np.average(values(r), axis=0, weights=dur),
                        *[v.sum() for v in masks([r]).values()],
                    ]
                )
    print(count, "decisions audited", flush=True)
    return {"lives.csv": out.getvalue(), "session.json": session()}


def masks_header():
    return list(masks(lives(Path("raw"), SEEDS[0], "fault")[:1]))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    for folder in [PREV] if args.save else [PREV, Path(__file__).resolve().parent]:
        print(folder.name, verify(folder / "SHA256SUMS"), flush=True)
    for name, text in audit().items():
        if args.save:
            with Path(name).open("x") as f:
                f.write(text)
        else:
            assert Path(name).read_text() == text
        print(name, len(text))
