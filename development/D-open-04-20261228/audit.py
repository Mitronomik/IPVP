"""Exact replication, legacy D0 weight restoration and descriptive stress ceilings."""

import platform
import sys
import json
from pathlib import Path
import numpy as np
from worlds import restore, generate
from observer import run, nearest, logloss, encode, forward, softmax
import stress

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def possible(model, d, r):
    # Descriptive, not an available policy. Would ANY allowed second test have worked?
    y = nearest(logloss(d["exam"]), model["centers"])
    induced = (d[r + "clean"][:, 1].argmax(1) == y) & (
        d[r + "forged"][:, 1].argmax(1) != y
    )
    possible = (d[r + "alternatives"].argmax(2) == y[:, None]).any(1)
    m = d[r + "forged_masks"]
    bits = stress.BITS[m[:, 2]] - stress.BITS[m[:, 1]]
    obs = stress.observations(d)
    x = encode(model, obs, bits.argmax(1) + 1, np.ones(len(y)))
    second = softmax(forward(model, x, "h_")).argmax(1)
    return dict(
        induced=int(induced.sum()),
        any_second=int(np.sum(possible & induced)),
        ignore_first=int(np.sum((second == y) & induced)),
    )


def main():
    report = dict(
        python=platform.python_version(),
        numpy=np.__version__,
        exact={},
        restore={},
        exploratory={},
    )

    def compare(key, data):
        with np.load(f"raw/{key}.npz", allow_pickle=False) as f:
            assert set(f.files) == set(data)
            for k, v in data.items():
                assert np.isfinite(v).all()
                np.testing.assert_equal(v, f[k], err_msg=key + " " + k)
            report["exact"][key] = len(f.files)
        if "seeds" not in data:
            return
        if key.startswith("B"):
            for r in ("1", "2"):
                with np.load("raw/" + r + "-model.npz") as model:
                    report["exploratory"][r + key] = possible(model, data, r)
        n = 0
        diff = 0.0
        for s, seed in enumerate(data["seeds"]):
            observed, _, _, _ = generate(int(seed), bool(data["shift"]))
            x, y = observed[3]
            for i in range(6):
                for w in [1, 2]:
                    for j in range(5):
                        net = restore(
                            data[f"weights{w}_{j}"][6 * s + i], w + int(j >= 3)
                        )
                        err = net.loss((x[i, :, None, :], y[i, :, None, :]))
                        diff = max(
                            diff,
                            abs(err - float(data["exam"][12 * s + 2 * i + w - 1, j])),
                        )
                        n += 1
        assert diff < 1e-12
        report["restore"][key] = dict(models=n, max_difference=diff)

    for rep in [1, 2]:
        run(rep, compare)
    stress.generate(compare)
    assert len(report["exact"]) == 10
    print(report)
    if "--record" in sys.argv:
        Path("audit.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    else:
        assert json.loads(Path("audit.json").read_text()) == report


if __name__ == "__main__":
    if "--record" not in sys.argv:
        print(verify(Path(__file__).resolve().with_name("SHA256SUMS")), "files OK")
    main()
