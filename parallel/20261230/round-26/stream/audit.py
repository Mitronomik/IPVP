"""Independent H26-C audit from saved trajectories only. No imports from stream."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy import stats


POLICIES = ("full", "recent", "F", "G", "no_R", "no_G", "mix")
FIELDS = {"x", "law", "angle", "f", "noise", "W", "out", "origin", "meta", "est",
          "val", "act", "width", "mse", "J", "measured", "key"}


def eq(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), (actual.keys(), expected.keys())
        for key in expected:
            eq(actual[key], expected[key])
    elif np.asarray(expected).dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, rtol=2e-9, atol=3e-11, equal_nan=False)
    else:
        np.testing.assert_array_equal(actual, expected)


def environment(row, seed, line, lo, hi):
    """Regenerate the stream, independently checking equations and segment bounds."""
    r = np.random.default_rng([seed, line])
    schedule = []
    pos = 0
    while len(schedule) < 50:
        if pos < 4:
            label = (0, 1, 0, 2)[pos]
        else:
            label = (schedule[-1]+int(r.integers(1, 3))) % 3
        length = int(r.integers(lo, hi+1))
        schedule += [label]*length
        pos += 1
    law = np.asarray(schedule[:50])
    eq(row["law"], law)
    starts = np.r_[0, 1+np.flatnonzero(np.diff(law))]
    eq(law[starts[:4]], [0, 1, 0, 2])
    lengths = np.diff(starts)
    assert np.all((lengths >= lo) & (lengths <= hi)) and 50-starts[-1] <= hi
    angle = r.uniform(-np.pi, np.pi)
    xy = r.uniform(-1, 1, (50, 24, 2))
    assert np.unique(xy.reshape(-1, 2), axis=0).shape == (1200, 2)
    assert np.array_equal(row["x"], xy) and row["angle"] == angle
    u = xy[..., 0]*np.cos(angle)+xy[..., 1]*np.sin(angle)
    v = xy[..., 1]*np.cos(angle)-xy[..., 0]*np.sin(angle)
    truth = np.empty_like(u)
    for k, basis in enumerate((np.tanh(u+v), np.sin(3*u-v), np.cos(u+2*v))):
        truth[law == k] = .4*basis[law == k]
    eps = r.normal(0., .04, (50, 24))
    weights = r.normal(size=(3, 32))
    weights[:2] *= 2.
    eq(row["f"], truth)
    assert np.array_equal(row["noise"], eps)
    assert np.array_equal(row["W"], weights)
    # Representatives of the first A return, as offsets among the 48 decisions.
    return truth+eps, int(starts[2]-2), int(starts[3]-2)


def ridge(x, y, penalty):
    """Fit from stacked examples with a ridge penalty via augmented least squares."""
    p = x.shape[1]
    a = np.vstack([np.sqrt(penalty)*np.eye(p), x])
    b = np.r_[np.zeros(p), y]
    return np.linalg.lstsq(a, b, rcond=None)[0]


def decide(values, allowed):
    return min(allowed, key=lambda a: (values[a], a))


def trajectory(row, signal):
    """Reconstruct every choice from completed observations before scoring its block."""
    w = row["W"]
    design = np.tanh(row["x"] @ w[:2]+w[2])
    observed = np.empty((50, 24))
    observed[:2] = signal[:2]
    models = {}
    fifo = []
    features = np.empty((48*3, 7))
    targets = np.empty(48*3)
    records = {k: [] for k in ("out", "origin", "meta", "est", "val", "act",
                                "width", "mse", "J", "measured")}
    for b in range(48):
        time = b+2
        past = design[b:time].reshape(48, 32)
        responses = observed[b:time].ravel()
        for option, width in enumerate((8, 32)):
            theta = np.zeros(32)
            theta[:width] = ridge(past[:36, :width], responses[:36], .1)
            models[2*b+option] = (theta, width)
        if b == 0:
            models[-1] = models[0]
        def validation(key):
            coef, size = models[key]
            error = past[36:] @ coef - responses[36:]
            return np.dot(error, error)/12 + size*.0000125
        origin = min(fifo, key=validation) if fifo else -1
        indexes = [2*b, 2*b+1, origin]
        theta = np.stack([models[j][0] for j in indexes])
        widths = np.array([models[j][1] for j in indexes]+[40])
        prices = widths*.0000125
        residuals = theta @ past[36:].T-responses[36:]
        val = np.array([validation(key) for key in indexes])
        # Do not use any targets from the pending block. Initial prior has mean zero.
        n = b*3
        meta = ridge(features[:n], targets[:n], .5)
        for k, errors in enumerate(residuals):
            features[n+k] = [float(k == 0), float(k == 1), float(k == 2),
                             np.dot(errors[:6], errors[:6])/6,
                             np.dot(errors[6:], errors[6:])/6,
                             abs(sum(errors)/12), widths[k]/32]
        estimate = val + features[n:n+3].dot(meta)
        choice = np.array([decide(estimate, (0, 1, 2)), decide(val, (0, 1, 2)), 0, 1,
                           decide(estimate, (0, 1)), decide(estimate, (0, 2)), 3])
        assert np.array_equal(choice, row["act"][b]), (row["key"], time, choice, row["act"][b])
        assert origin == row["origin"][b], (row["key"], time, origin)
        # Bank contains the validation winner of each prior block, regardless of deployment.
        fifo.append(2*b+decide(val, (0, 1)))
        if len(fifo) > 8:
            del fifo[0]
        # Only now use the current block. Reconstruct the physical observation then
        # invert the known action. Comparison policies get the same disturbance.
        command = -(theta @ design[time].T)
        command = np.vstack([command, (command[0]+command[1])*.5])
        measured = signal[time]+command[choice[0]]
        observed[time] = row["measured"][b]-command[choice[0]]
        assert np.allclose(observed[time], signal[time], rtol=2e-9, atol=3e-11)
        mse = np.mean(np.square(command + observed[time]), axis=1)
        cost = mse+prices
        targets[n:n+3] = cost[:3]-val
        for key, value in zip(records, (theta[:2], origin, meta, estimate, val, choice, widths,
                                        mse, cost, measured), strict=True):
            records[key].append(value)
    computed = {key: np.asarray(seq) for key, seq in records.items()}
    for key in computed:
        eq(row[key], computed[key])
    return computed


def summarize(episodes, windows):
    """Pair by line and select policy outcomes separately, including deployment price."""
    selected = {}
    selections = np.stack([a["act"] for a in episodes])
    for key in ("J", "mse", "width"):
        selected[key] = np.stack([r[key][np.arange(48)[:, None], r["act"]] for r in episodes])
    J = selected["J"]
    eq(J, selected["mse"]+selected["width"]*.0000125)
    oracle = np.mean([r["J"][:, :3].min(axis=1).mean() for r in episodes])
    first = np.stack([a[start] for a, (start, _) in zip(selected["mse"], windows)])
    later = np.concatenate([a[start+1:stop] for a, (start, stop) in zip(selected["mse"], windows)])
    def table(values):
        return dict(zip(POLICIES, values, strict=True))
    counts = [np.bincount(selections[..., k].ravel(), minlength=4) for k in range(7)]
    rows = {}
    for j in range(1, 7):
        line_diffs = (J[..., j]-J[..., 0]).mean(1)
        t = stats.ttest_1samp(line_diffs, 0.)
        ci = t.confidence_interval()
        rows[POLICIES[j]] = dict(mean=line_diffs.mean(), low=ci.low, high=ci.high,
                                 p=t.pvalue, series=line_diffs.reshape(4, 32).mean(1))
    p = np.array([r["p"] for r in rows.values()])
    order = np.argsort(p)
    holm = np.maximum.accumulate(p[order]*np.arange(6, 0, -1)).clip(0, 1)
    for row, adj in zip(rows.values(), holm[order.argsort()], strict=True):
        row.update(holm=adj, passed=bool(row["low"] > 0 and row["high"] > 0
                                         and adj <= .05 and np.sum(row["series"] > 0) >= 3))
    return dict(tests=rows, passed=all(r["passed"] for r in rows.values()),
                J=table(J.mean((0, 1))), MSE=table(selected["mse"].mean((0, 1))),
                width=table(selected["width"].mean((0, 1))), choices=table(counts),
                oracle=oracle, first_return_MSE=table(first.mean(0)),
                later_return_MSE=table(later.mean(0)), later_blocks=len(later))


def audit(folder):
    saved = json.loads((folder/"summary.json").read_text())
    outcomes = {}
    for panel, start, lo, hi in [("long", 266101, 4, 8), ("fast", 266201, 1, 3)]:
        with np.load(folder/(panel+".npz"), allow_pickle=False) as f:
            assert set(f.files) == FIELDS
            d = dict(f)
        assert all(len(x) == 128 and np.isfinite(x).all() for x in d.values())
        windows, trajectories = [], []
        for i in range(128):
            row = {k: v[i] for k, v in d.items()}
            seed, line = start+i//32, i % 32
            assert np.array_equal(row["key"], [seed, line])
            signal, early, last = environment(row, seed, line, lo, hi)
            windows.append((early, last))
            trajectories.append(trajectory(row, signal))
        result = summarize(trajectories, windows)
        eq(saved[panel], result)
        outcomes[panel] = result["passed"]
        print(panel, "128 streams, 6144 decisions, 7 policies, seeds, regimes, W, 36/12 split,",
              "F/G coefficients, archive, pre-choice meta regression, observations, all prices,",
              "6 paired tests and returns verified. Passed", result["passed"])
    assert set(saved) == {"long", "fast", "passed"}
    assert saved["passed"] == all(outcomes.values())
    print("Both panels independently verified. Overall passed", all(outcomes.values()))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B audit.py RESULTS")
    audit(Path(sys.argv[1]))
