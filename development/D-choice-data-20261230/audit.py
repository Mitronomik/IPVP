"""Reconcile collected data with independent archives. No optimization or refitting."""

import gzip
import hashlib
import json
import sys
import numpy as np
from numpy.testing import assert_array_equal as same, assert_allclose
from collect import ACTIONS, H19, H20, HERE, PARTS, ROOT, arrays, diagnosis
from dataset import (
    OPEN,
    OPEN_PRICE,
    choice,
    diagnostic,
    load_npz,
    open11,
    shards,
    training_blocks,
)
from build import render

sys.path.insert(0, str(ROOT))
from tools.verify import verify  # noqa: E402

PAR = ROOT / "parallel/20261230"


def close(a, b):
    assert_allclose(a, b, rtol=0, atol=1.0e-12, equal_nan=False)


def check_choices():
    parents = set()
    nmatch = nwork = nvalid = ntotal = 0
    for part, (peer, base, n) in PARTS.items():
        d = arrays(H19, part)
        weights = arrays(H19, part + "-weights")
        twins = arrays(H20, peer + "-raw")
        same(weights["start"], twins["start"])
        assert weights["start"].tobytes() == twins["start"].tobytes()
        keys, x, y = choice(part)
        assert set(x) == {"x", "history", "world", "node", "edge", "available", "price"}
        assert all(np.isfinite(v).all() for v in x.values())
        same(keys["H19"], d["seeds"])
        same(keys["H19"], [(base + i, j) for i in range(4) for j in range(n)])
        same(
            keys["H20"],
            [(diagnosis.PARTS[peer][0] + i, j) for i in range(4) for j in range(n)],
        )
        parents.update(w.tobytes() for w in weights["start"])
        for kind in ("outcomes", "blocks", "endpoints"):
            records = shards(part, kind)
            same(np.concatenate([s["seeds"] for s in records]), keys["H19"])
            if kind == "outcomes":
                for s in records:
                    same(s["actions"], ACTIONS)
                width = np.concatenate([s["width"] for s in records])
                book = np.concatenate([s["ledger"] for s in records])
            if kind == "blocks":
                digest = np.concatenate([s["sha256"] for s in records])
            if kind == "endpoints":
                end = np.concatenate([s["weights"] for s in records])
        same(width, x["x"][..., 0] * 12)
        assert set(np.unique(width)) == {3, 6, 9}
        mask = x["available"]
        same(mask.sum(-1), np.where(width < 9, 5, 3))
        assert np.isfinite(book[mask]).all() and np.isnan(book[~mask]).all()
        assert (
            np.isfinite(end[mask[..., 1:]]).all()
            and np.isnan(end[~mask[..., 1:]]).all()
        )
        assert (book[mask][..., :2] >= 0).all()
        same(digest[:, 1:, :, 0], digest[:, :-1, :, 1])
        for record in digest.reshape(-1, 16, 32):
            assert len({v.tobytes() for v in record}) == 16
        for t in (0, 1, 3):
            for source in ("R", "N"):
                training_blocks(part, base, 0, t, source)
                training_blocks(part, base + 3, n - 1, t, source)
        for k in range(5):
            valid = mask[..., k]
            m = width[valid, None] + 3 * int(k >= 3)
            fee = np.array([12000, 0, 0, 0])
            price = 1200 * m * (m + 6)
            steps = ((810000 - fee) // price) * int(k != 0)
            same(book[:, :, k][valid][..., 3], steps)
            same(book[:, :, k][valid][..., 2], steps * price + fee)
        for act, k in enumerate((2, 4)):
            valid = mask[..., k]
            close(book[:, :, k][valid], d["panel"][:, :, 0, act][valid])
            actual = d["route"] == act
            same(end[:, :, k - 1][actual], weights["weights"][actual])
            nwork += int(actual.sum())
            nmatch += int(valid.sum())
        assert not y["optimal"][~mask].any()
        assert np.all(y["optimal"].any(-1))
        for price in (0.0, 0.001, 0.01, 0.05):
            shifted = choice(part, price)[2]
            same(shifted["optimal"][..., [2, 4]].any(-1), y["threshold"] >= price)
        nvalid += int(mask.sum())
        ntotal += width.size
    assert (ntotal, nvalid, nmatch, nwork) == (3328, 14764, 5718, 2537)
    print(
        "H19/H20 starts 832, unique",
        len(parents),
        "states",
        ntotal,
        "alternatives",
        nvalid,
    )
    print("H19 F/G ledgers", nmatch, "actual final weights", nwork)
    for price in (-1, np.inf, np.nan):
        try:
            choice(price=price)
        except ValueError:
            continue
        raise AssertionError("Invalid price accepted")


def check_archives():
    routing = arrays(ROOT / "development/D-routing-20-20261230", "paired")
    training = 0
    for part in ("diagnosis", "routing", "test", "confirm"):
        keys, x, y = diagnostic(part)
        d = arrays(H20, part)
        assert set(x) == {"context", "tariff"}
        assert x["context"].shape == (*d["cause"].shape, 9)
        same(
            np.sort(d["cause"], axis=1),
            np.broadcast_to(np.arange(3)[None, :, None], d["cause"].shape),
        )
        same(x["context"][:, :, 0, -2:], 0)
        same(y["passive"], d["loss"][..., 0])
        if part in ("diagnosis", "routing"):
            training += d["cause"].size
            continue
        same(keys["H20"], routing[part + "_seeds"])
        same(y["qaction"], d["qaction"])
        close(y["j"], routing[part + "_J"])
        budget = load_npz(PAR / f"round-20/equal/{part}-budget.npz")
        close(budget["fixed"], y["j"][..., 1:] - x["tariff"][..., 1:] + 0.0006)
        noisy = load_npz(PAR / f"round-20/noise/{part}-noisy.npz")
        found = (noisy["cause"] == 0)[..., None] & (
            noisy["dnode"] == noisy["target"][:, None, :, None]
        )
        loc = found.sum((0, 1, 2))
        hit = int((d["prob"][..., 0, :].argmax(-1) == d["cause"]).sum())
        a = arrays(H19, part)
        enable = arrays(H19, part + "-graph")["x"][..., 0] < 0.75
        panel = a["panel"][:, :, 0][enable]
        j = (0.8 * panel[..., 0] + 0.2 * panel[..., 1] + 5e-10 * panel[..., 2]).mean(-1)
        grow = int((j[:, 1] < j[:, 0]).sum())
        g = load_npz(PAR / f"round-19/twins/{part}.npz")["grow"]
        switches = int((g[:, :, 0] != g[:, :, 1]).sum())
        row = [len(j), grow, switches, hit, *loc.tolist()]
        same(
            row,
            [483, 20, 1, 1171, 485, 462]
            if part == "test"
            else [483, 21, 3, 1183, 493, 462],
        )
        print(
            part,
            "H19 eligible / G<F / twin changes, H20 correct / noisy addresses",
            row,
        )
    assert training == 9984
    a, b = open11("A"), open11("B")
    same(a[0]["world"], b[0]["world"])
    same(len(np.unique(a[0]["world"])), 4608)
    for keys, x, y in (a, b):
        same(y["best"], y["j"].argmin(-1))
        assert np.isfinite(x["features"]).all()
    same_rows = np.arange(4608) % 6 != 5
    for group in (1, 2):
        for k in a[group]:
            same(a[group][k][same_rows], b[group][k][same_rows])
    hits = 0
    for seed in (610001, 620001, 630001):
        d = load_npz(OPEN / f"raw/trial{seed}.npz")
        hits += int(
            (
                d["path"][:, :5, 0, 0, 0]
                == (d["mse"][:, :5, 0] + OPEN_PRICE).argmin(-1)
            ).sum()
        )
    assert hits == 1283
    print(
        "Open 11 A/B 4608 world keys, 9216 rows each, 7680 reused, first choices",
        hits,
        "/ 1440",
    )


def check_sources():
    frozen = json.loads((HERE / "sources.json").read_text())
    for name, item in frozen["manifests"].items():
        manifest = ROOT / name
        assert hashlib.sha256(manifest.read_bytes()).hexdigest() == item["sha256"], name
        assert verify(manifest) == item["files"], name
    print("Source manifests verified", len(frozen["manifests"]))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check_sources()
    check_choices()
    check_archives()
    table, report = render()
    assert gzip.decompress((HERE / "derived/labels.csv.gz").read_bytes()) == table
    assert (HERE / "derived/summary.json").read_bytes() == report
    print("Derived table and summary reproduced")
    print("Package files verified", verify(HERE / "SHA256SUMS"))
