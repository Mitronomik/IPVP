"""Audit stored states, information boundary, costs and exact replay; no new sample."""

from pathlib import Path
import json
import sys
import platform
import numpy as np
from experiment import run, make_quad, reload_model, OPERATIONS, PRICES, infer, decide
from paired import generate
from no_price import generate as generate_free

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from verify import verify


def audit():
    receipt = dict(
        python=platform.python_version(), numpy=np.__version__, reproduced={}, panels={}
    )
    saved = {}
    for i in [1, 2]:
        with np.load(f"raw/{i}-controller.npz", allow_pickle=False) as f:
            saved[i] = dict(f)

    def compare(name, log):
        with np.load(f"raw/{name}.npz", allow_pickle=False) as old:
            assert set(log) == set(old.files)
            for key, arr in log.items():
                np.testing.assert_equal(arr, old[key], err_msg=f"{name}/{key}")
            receipt["reproduced"][name] = len(old.files)
        if "seeds" not in log:
            return
        B = name.startswith("B")
        transfer = tuple(log["transfer"]) if B else bool(log["transfer"])
        n = len(log["seeds"]) * 4
        xx = log["features"].reshape(-1, 4, 4, 32)
        assert np.all(xx[:, :, 0] == xx[:, 0:1, 0])
        assert np.all(xx[:, :3, 2] == xx[:, 0:1, 2])
        for r in [1, 2] if B else [int(name[0])]:
            suffix = str(r) if B else ""
            p = infer(saved[r], log["features"])
            ask, active = decide(p)
            np.testing.assert_equal(ask, log["ask" + suffix])
            np.testing.assert_equal(active, log["active" + suffix])
        assert np.all(log["exam"][:, :4] + 1e-12 >= log["rank_floor"][:, None])
        maxdiff = 0.0
        for j, s in enumerate(log["seeds"]):
            x, y = make_quad(int(s), transfer)[4]
            for i in range(4):
                for col, label in enumerate(("start", *OPERATIONS)):
                    m = reload_model(log, label, 4 * j + i)
                    d = abs(
                        m.loss((x[i, :, None, :], y[i, :, None, :]))
                        - log["exam"][4 * j + i, col]
                    )
                    maxdiff = max(maxdiff, float(d))
        assert maxdiff < 1e-12
        loss = log["exam"][3::4, 1:]
        gap = np.min(loss[:, :3], 1) - loss[:, 3]
        receipt["panels"][name] = dict(
            worlds=n,
            restored=5 * n,
            max_difference=maxdiff,
            A_better_raw=int(np.sum(gap > 0)),
            A_better_costed=int(np.sum((loss + PRICES).argmin(1) == 3)),
            mean_raw_gain=float(gap.mean()),
        )

    for r in (1, 2):
        run(r, lambda key, data: compare(f"{r}-{key}", data))
    generate(compare)
    generate_free(compare)
    assert len(receipt["reproduced"]) == 14
    raw = json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    if "--record" in sys.argv:
        Path("audit.json").write_text(raw)
    else:
        assert json.loads(Path("audit.json").read_text()) == receipt
    print(
        len(receipt["reproduced"]),
        "exact archives;",
        sum(s["restored"] for s in receipt["panels"].values()),
        "restored models",
    )


if __name__ == "__main__":
    if "--record" not in sys.argv:
        print(
            verify(Path(__file__).resolve().with_name("SHA256SUMS")), "files verified"
        )
    audit()
