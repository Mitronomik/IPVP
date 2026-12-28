"""Reconstruct checkpoint, verify copied weights independently of dates, audit summaries."""

import sys
import csv
import io
import json
from pathlib import Path
import numpy as np
from agent16 import PREV, Graph, Agent, RATE, SPACE
from world16 import World, SEEDS, MODES, policy
from trial16 import matches, FIELDS, METRICS
from measure16 import report
from transfer16 import report as report_b
from trace16 import trace
from figure16 import figure

sys.path.append(str(PREV.parents[1] / "tools"))
from verify import verify  # noqa: E402

SNAP = Path("session.json")


def network():
    with np.load(f"raw/train{SEEDS[0]}.npz") as f:
        return policy(f)


def replay(save=False):
    net = network()
    a = Agent("learned", net)
    w = World(SEEDS[0] + 5000, "mix")
    with np.load(f"raw/mix{SEEDS[0]}.npz") as f:
        err = f["0_err"][0]
        width = f["0_width"][0]
    for i, (x, y) in enumerate(zip(w.x, w.y)):
        if i == 600:
            state = json.dumps(a.state(), allow_nan=False, indent=2) + "\n"
            if save:
                return state
            assert state == SNAP.read_text()
            b = Agent.load(json.loads(state), net)
        pred, row = a.step(x, y)
        assert np.float32(np.mean((pred - w.target[i]) ** 2)) == err[i]
        assert a.g.width == width[i]
        if i >= 600:
            pred2, row2 = b.step(x, y)
            np.testing.assert_array_equal(pred, pred2)
            assert row == row2
    assert a.state() == b.state()
    print("restored exactly", 600, a.t, len(a.bank))


def detail():
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "stage",
            "seed",
            "section",
            "start",
            "keys",
            "active",
            "sources",
            "archived",
            "correct_prior",
            "correct_any",
            "late_source",
            "wrong",
            "old_sign",
            "novel",
            "two_sources",
            "assembled",
            "delta_a",
            "delta_b",
            "mse32",
        ]
    )
    for stage, folder, off in (("A", "raw", 5000), ("B", "transfer", 8000)):
        for s in SEEDS:
            with np.load(f"{folder}/mix{s}.npz") as f:
                for i in range(12):
                    w = World(s + off + i, "mix")
                    states = [
                        (t, Graph.load(d))
                        for t, d in json.loads(f[f"{i}_weights"].tobytes())
                    ]
                    ev = f[f"{i}_events"]
                    saves = {
                        int(t): next(g for q, g in reversed(states) if q < t)
                        for t in ev[(ev[:, 0] == 0) & (ev[:, 3] == 1), 1]
                    }
                    for j in range(4, 10):
                        start = w.cuts[j]
                        g = next(g for q, g in reversed(states) if q <= start + 32)
                        row = dict(zip(FIELDS, f[f"{i}_exam"][0, j - 4]))
                        correct = early = late = wrong = stale = 0
                        keys = w.sets[j]
                        for p, (k, t) in enumerate(zip(g.keys, g.src)):
                            if not t:
                                continue
                            source = saves[t]
                            assert np.array_equal(
                                source.block(source.keys.index(k)), g.block(p)
                            )
                            if k in keys and matches(g.block(p), w.weight(j, k)):
                                correct += 1
                                if t <= start:
                                    early += 1
                                else:
                                    late += 1
                            else:
                                wrong += 1
                            if k == keys[2] and matches(g.block(p), w.w[k]):
                                stale += 1
                        assert (
                            early == row["correct"]
                            and correct + wrong == row["borrowed"]
                        )
                        writer.writerow(
                            [
                                stage,
                                w.seed,
                                j + 1,
                                start + 1,
                                *[" ".join(map(str, v)) for v in (keys, g.keys, g.src)],
                                int(row["borrowed"]),
                                early,
                                correct,
                                late,
                                wrong,
                                stale,
                                *[
                                    row[k]
                                    for k in (
                                        "novel",
                                        "two_sources",
                                        "assembled",
                                        "delta_a",
                                        "delta_b",
                                        "mse32",
                                    )
                                ],
                            ]
                        )
    return out.getvalue()


def audit():
    count = 0
    for folder, modes in (("raw", MODES), ("transfer", ("mix",))):
        for mode in modes:
            for seed in SEEDS:
                with np.load(f"{folder}/{mode}{seed}.npz", allow_pickle=False) as f:
                    count += len(f.files)
                    for i in range(12):
                        m = f[f"{i}_metrics"]
                        err = f[f"{i}_err"]
                        assert np.isfinite(err).all()
                        assert (m[:, METRICS.index("peak")] <= SPACE).all()
                        assert (
                            m[:, METRICS.index("used")] <= RATE * err.shape[1]
                        ).all()
                        np.testing.assert_allclose(
                            err.mean(axis=1, dtype=float), m[:, 0], rtol=1e-6
                        )
    for s in SEEDS:
        with np.load(f"raw/train{s}.npz") as f:
            count += len(f.files)
    print(count, "arrays")
    assert report() == Path("summary.json").read_text()
    assert report_b() == Path("transfer/summary.json").read_text()
    assert trace() == Path("late.json").read_text()
    assert figure() == Path("assembly.svg").read_text()
    assert detail() == Path("components.csv").read_text()
    replay()


if __name__ == "__main__":
    for directory in (PREV, Path(__file__).resolve().parent):
        print(directory.name, verify(directory / "SHA256SUMS"), "verified")
    audit()
