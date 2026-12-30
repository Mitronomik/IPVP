"""Open 04B. Within-width controls and a misleading first measurement."""

from pathlib import Path
import sys
import json
import numpy as np
from worlds import episodes
from observer import ask, observations, logloss, nearest, forward, encode, BITS, softmax
from assess import nll, ci


def challenge(model, d, typical):
    obs = observations(d)
    n = len(obs)
    ids = np.arange(n)
    clean = ask(model, obs)

    def fixed(x, m):
        return softmax(forward(model, encode(model, x, m, np.ones(n)), "h_"))

    other = obs.copy()
    other[:, 1:3] = np.roll(obs[:, 1:3], -12, axis=0)
    mean = obs.copy()
    mean[:, 1:3] = typical[ids % 2]
    selected = clean["masks"][:, 2]
    forged = obs.copy()
    first = clean["masks"][:, 1]
    cols = 3 + 2 * (first - 1)
    donor = (ids // 12) * 12 + (5 - (ids // 2) % 6) * 2 + ids % 2
    for j in (0, 1):
        forged[ids, cols + j] = obs[donor, cols + j]
    fake = ask(model, forged)
    assert np.array_equal(fake["masks"][:, 1], first)
    options = (
        np.where((BITS[5:11][None, :, :] * BITS[first][:, None, :]).sum(2) == 1)[
            1
        ].reshape(n, 3)
        + 5
    )
    alternatives = np.stack([fixed(forged, m) for m in options.T], axis=1)
    assert np.allclose(
        alternatives[ids, (options == fake["masks"][:, 2, None]).argmax(1)],
        fake["posterior"][:, 2],
    )
    return dict(
        clean=clean["posterior"],
        clean_masks=clean["masks"],
        other=fixed(other, selected),
        mean=fixed(mean, selected),
        donor=donor,
        forged=fake["posterior"],
        forged_masks=fake["masks"],
        alternatives=alternatives,
        alternative_masks=options,
    )


def generate(emit):
    for tag, start in [("I", 105001), ("T", 106001)]:
        d = episodes(np.arange(start, start + 32), tag == "T")
        for r in [1, 2]:
            with np.load(f"raw/{r}-model.npz") as f:
                model = dict(f)
            with np.load(f"raw/{r}-train.npz") as tr:
                typical = (
                    np.exp(logloss(tr["history"]).reshape(-1, 2, 2).mean(0)) - 0.001
                )
            for key, arr in challenge(model, d, typical).items():
                d[str(r) + key] = arr
        emit("B" + tag, d)


def evaluate(d, model, r):
    z = logloss(d["exam"])
    y = nearest(z, model["centers"])
    true = d[r + "clean"]
    false = d[r + "forged"]
    alt = d[r + "alternatives"]
    a = np.arange(len(y)) % 12 >= 6
    forecasts = dict(own=true[:, 2], other=d[r + "other"], mean=d[r + "mean"])
    err = {
        k: ((p @ model["centers"] - z) ** 2).mean(1)[a] for k, p in forecasts.items()
    }
    gains = {
        k: float(1 - err["own"].mean() / e.mean()) for k, e in err.items() if k != "own"
    }
    induced = (true[:, 1].argmax(1) == y) & (false[:, 1].argmax(1) != y)
    corrected = false[:, 2].argmax(1) == y
    chance = (alt.argmax(2) == y[:, None]).mean(1)
    selected = float(corrected[induced].mean()) if induced.any() else None
    random = float(chance[induced].mean()) if induced.any() else None
    surprise = nll(false[:, 2], y)
    base = nll(true[:, 2], y)
    random_loss = np.stack([nll(q, y) for q in alt.transpose(1, 0, 2)]).mean(0)
    return dict(
        error={k: ci(v) for k, v in err.items()},
        gain=gains,
        delta={k: ci(err["own"] - v) for k, v in err.items() if k != "own"},
        personal=bool(min(gains.values()) >= 0.05),
        induced=int(induced.sum()),
        corrected=int((induced & corrected).sum()),
        fraction=selected,
        random_fraction=random,
        change_query=int(
            np.sum(d[r + "clean_masks"][:, 2] != d[r + "forged_masks"][:, 2])
        ),
        revision=(
            bool(selected >= 0.35 and selected - random >= 0.05)
            if induced.sum() >= 20
            else None
        ),
        clean_nll=ci(base),
        misled_nll=ci(surprise),
        random_nll=ci(random_loss),
        excess_clean=ci(surprise - base),
        excess_random=ci(surprise - random_loss),
    )


def report():
    result = {}
    for tag in "IT":
        with np.load("raw/B" + tag + ".npz") as f:
            d = dict(f)
        for r in "12":
            with np.load("raw/" + r + "-model.npz") as model:
                result[r + tag] = evaluate(d, model, r)
            print(r, tag, result[r + tag])
    Path("stress_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "--run" in sys.argv:

        def save(key, log):
            with open("raw/" + key + ".npz", "xb") as f:
                np.savez_compressed(f, **log)

        generate(save)
    report()
