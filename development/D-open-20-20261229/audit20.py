"""Audit all trained rankers, active graphs, held-out errors, and a live checkpoint."""

import argparse
import csv
import io
import json
from pathlib import Path
import sys
import numpy as np
from agent20 import PREV, Ranker, Window, Graph
from world20 import SEEDS, TRAIN, book, history, stream, KINDS
from measure20 import report, prior_cases
from complement20 import context, pick, report as second

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def decode(words, code):
    return [(str(words[i]), int(j)) for i, j in code if i >= 0]


def validate_graph(words, active, output, x, target=None, mse=None):
    keys = decode(words, active)
    width = 4 + sum(len(w) for w, j in keys)
    assert not output[width:].any()
    g = Graph(tuple(keys), output[:width])
    if target is not None:
        np.testing.assert_allclose(
            np.mean((g.predict(x) - target) ** 2), mse, rtol=1.0e-10
        )
    return g


def audit():
    assert (
        report() == Path("summary.json").read_text()
        and second() == Path("complement/summary.json").read_text()
    )
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(
        [
            "stage",
            "seed",
            "task",
            "kind",
            "law",
            "top3",
            "active",
            "mse",
            "strict",
            "historical_miss",
        ]
    )
    _, missed = prior_cases()
    checkpoint = ""

    def record(label, seed, t, kind, words, truth, v, x, target, miss=""):
        ids = v["ids"][0]
        active = v["active"][0]
        m = v["metrics"][0]
        g = validate_graph(words, active, v["output"], x, target, m[0])
        assert all(i in ids for i, j in active if i >= 0)
        strict = (
            len(truth) == 2
            and set(g.keys) == set(truth)
            and m[4 if label == "C" else 5] - m[0] >= 0.02
        )
        assert strict == bool(m[3 if label == "C" else 4])

        def fmt(seq):
            return " ".join(f"{w}@{i}" for w, i in seq)

        writer.writerow(
            [
                label,
                seed,
                t,
                kind,
                fmt(truth),
                " ".join(words[k] for k in ids if k >= 0),
                fmt(g.keys),
                m[0],
                int(strict),
                miss,
            ]
        )

    for si, s in enumerate(SEEDS):
        main = read(f"raw/main{s}.npz")
        hist = read(f"raw/history{s}.npz")
        extra = read(f"complement/extra{s}.npz")
        for b in range(10):
            words = book(s, b)
            for label, data, offset in (("A", main, 100), ("C", extra, 500)):
                is_c = label == "C"
                seed = s + offset + b
                agents = [Ranker(seed), Ranker(seed)]
                np.testing.assert_array_equal(agents[0].hidden, data["hidden"][b])
                seen = set()
                for t, (kind, keys, x, y, target) in enumerate(stream(seed, words)):
                    w = Window(words, x[:48], y[:48])
                    if is_c:
                        lead, f = context(w)
                    else:
                        f = w.features
                    pair = frozenset(word for word, _ in keys)
                    if t < TRAIN:
                        if kind == 1:
                            seen.add(pair)
                        for j, a in enumerate(agents):
                            ids = data["seen"][b, t, j]
                            if not data["probe"][b, t]:
                                np.testing.assert_array_equal(
                                    ids,
                                    pick(lead, a.scores(f)) if is_c else a.retrieve(w),
                                )
                            gains = data["gains"][b, t, j]
                            a.update(
                                f[ids[int(is_c) :]],
                                gains[data["permutation"][b, t]] if j else gains,
                            )
                            if (t + 1) % 20 == 0:
                                np.testing.assert_array_equal(
                                    a.w, data["checkpoints"][b, t // 20, j]
                                )
                        g = validate_graph(
                            words, data["chosen"][b, t, 0], data["graph"][b, t], x
                        )
                        np.testing.assert_allclose(
                            g.weights,
                            w.fit([(words.index(k), j) for k, j in g.keys]).weights,
                        )
                        if seed == SEEDS[0] + 100 and t == 59:
                            checkpoint = (
                                json.dumps(
                                    dict(
                                        seed=seed,
                                        next_task=60,
                                        words=words,
                                        ranker=agents[0].state(),
                                    ),
                                    indent=2,
                                )
                                + "\n"
                            )
                            agents[0] = Ranker.load(json.loads(checkpoint)["ranker"])
                    else:
                        if kind == 1:
                            assert pair not in seen
                        v = {
                            k: data[("" if is_c else "test_") + k][b, t - TRAIN]
                            for k in ("ids", "metrics", "active", "output")
                        }
                        np.testing.assert_array_equal(
                            v["ids"][0],
                            pick(lead, agents[0].scores(f))
                            if is_c
                            else agents[0].retrieve(w),
                        )
                        record(
                            label,
                            seed,
                            t + 1,
                            KINDS[kind],
                            words,
                            keys,
                            v,
                            x[64:],
                            target,
                        )
                np.testing.assert_array_equal(
                    data["inverse"][b], np.stack([a.p for a in agents])
                )
            for t, (old, keys, x, y, test, target) in enumerate(history(s, b)):
                v = {k: hist[k][b, t] for k in ("ids", "metrics", "active", "output")}
                assert list(hist["vocabulary"][b, t, : len(old)]) == old
                record(
                    "B",
                    s - 100000 + 100 + b,
                    t + 13,
                    "known" if hist["known"][b, t] else "absent",
                    old,
                    keys,
                    v,
                    test,
                    target,
                    int(missed[si * 10 + b, t]),
                )
    return {"cases.csv": table.getvalue(), "session.json": checkpoint}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    for folder in [PREV] if args.save else [PREV, Path(__file__).resolve().parent]:
        print(folder.name, verify(folder / "SHA256SUMS"), flush=True)
    for path, text in audit().items():
        if args.save:
            with Path(path).open("x") as f:
                f.write(text)
        else:
            assert Path(path).read_text() == text
        print(path, len(text))
