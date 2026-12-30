"""Read-only loaders. Keys, observations and hindsight labels are separate."""

import numpy as np
from collect import ACTIONS, H19, H20, HERE, PARTS, ROOT, arrays, diagnosis

OPEN = ROOT / "development/D-open-11-20261228"
OPEN_ACTIONS = ("stop", "ask", "fit", "grow")
OPEN_PRICE = np.array([0.0, 0.010, 0.003, 0.018])
FEATURES = ("x", "history", "world", "node", "edge")


def load_npz(file):
    with np.load(file, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def shards(part, kind="outcomes", folder=HERE / "raw"):
    _, base, _ = PARTS[part]
    return [load_npz(folder / f"{kind}-{base+i}.npz") for i in range(4)]


def choice(part="prior", price=0.0):
    """H19 starts x decisions. Price is an extra fee per whole fresh package."""
    if not np.isscalar(price) or not np.isfinite(price) or price < 0:
        raise ValueError("price must be a nonnegative, finite scalar")
    peer = PARTS[part][0]
    graph = arrays(H19, part + "-graph")
    data = shards(part)
    ids = np.concatenate([a["seeds"] for a in data])
    keys = {"H19": ids, "H20": arrays(H20, peer)["seeds"]}
    obs = {k: graph[k] for k in FEATURES}
    # Availability follows from the width, never from a future loss.
    available = np.ones((*obs["x"].shape[:2], len(ACTIONS)), dtype=bool)
    available[..., 3:] = obs["x"][..., :1] < 0.75
    obs["available"] = available
    obs["price"] = np.full(ids.shape[:1] + (4,), price, dtype=float)
    ledger = np.concatenate([a["ledger"] for a in data])
    current, old, mac, steps = np.moveaxis(ledger, -1, 0)
    j0 = (0.8 * current + 0.2 * old + 5e-10 * mac).mean(-1)
    threshold = np.nanmin(j0[..., [0, 1, 3]], -1) - np.nanmin(j0[..., [2, 4]], -1)
    cost = j0 + np.array([0, 0, price, 0, price])
    labels = dict(
        j0=j0,
        j=cost,
        threshold=threshold,
        current=current,
        old=old,
        mac=mac,
        steps=steps,
        optimal=cost == np.nanmin(cost, -1, keepdims=True),
    )
    return keys, obs, labels


def diagnostic(part="diagnosis"):
    """H20 starts x related histories x steps. Frozen readout, no fitting."""
    if part not in diagnosis.PARTS:
        raise ValueError(part)
    d = arrays(H20, part)
    keys = {"H20": d["seeds"]}
    if part in ("diagnosis", "routing"):
        related = "prior" if part == "diagnosis" else "terminal"
        keys["H19"] = arrays(H19, related)["seeds"]
    obs = dict(context=diagnosis.pack_context(d), tariff=diagnosis.broad(d["tariff"]))
    weights = {}
    for key, value in arrays(H20, "models").items():
        name, layer = key.rsplit("_", 1)
        weights.setdefault(name, {})[layer] = value
    qaction = diagnosis.heads(d, weights)["qaction"]
    mse = np.take_along_axis(d["loss"], qaction, axis=-1)
    j = mse + diagnosis.FEE * (qaction != 0) + obs["tariff"]
    labels = dict(
        cause=d["cause"],
        qaction=qaction,
        j=j,
        passive=d["loss"][..., 0],
        repair_mse=d["loss"],
    )
    return keys, obs, labels


def open11(version="B"):
    """Same 4,608 world keys for A and B. Keep both visits together."""
    if version not in ("A", "B"):
        raise ValueError(version)
    rows = []
    for seed in (610001, 620001, 630001):
        d = load_npz(OPEN / f"raw/policy{seed}.npz")
        patch = np.repeat(np.arange(1536) % 6 == 5, 2)
        if version == "B":
            b = load_npz(OPEN / f"paired/paired{seed}.npz")
            for key in ("features", "mse", "labels"):
                d[key][patch] = b[key]
        rows.append(
            (np.arange(seed + 1, seed + 1537), d["features"], d["mse"], d["labels"])
        )
    world, x, mse, best = (np.concatenate(c) for c in zip(*rows))
    mse = mse.reshape(-1, 2, 4)
    return (
        dict(world=world),
        dict(features=x.reshape(-1, 2, 13)),
        dict(mse=mse, j=mse + OPEN_PRICE, best=best.reshape(-1, 2)),
    )


def training_blocks(part, seed, line, step, source):
    """External simulator only. Return an archived R or N package with verified hashes."""
    from collect import batch, digest

    _, base, size = PARTS[part]
    if (
        seed not in range(base, base + 4)
        or line not in range(size)
        or step not in range(4)
    ):
        raise IndexError("unknown H19 decision")
    if source not in ("R", "N"):
        raise ValueError(source)
    raw = arrays(H19, part)
    idx = (seed - base) * size + line
    ids = seed, line
    np.testing.assert_array_equal(raw["seeds"][idx], ids)
    saved = load_npz(HERE / f"raw/blocks-{seed}.npz")["sha256"][line, step]
    old = source == "R" and step == 0
    key = 100 + int(raw["warm"][idx]) - 4 if old else 300
    t = step - int(source == "R" and step > 0)
    pairs = []
    for j in range(4):
        pair = batch(ids, raw["law"][idx], raw["motor"][idx], t, key + j, 40, old)
        np.testing.assert_array_equal(digest(*pair), saved[j, int(source == "N")])
        pairs.append(pair)
    return pairs
