"""Preregistered paired tests. Intervals cluster all conditions of one seed."""

from pathlib import Path
import json
import numpy as np
from agent12 import GROUPS
from lab12 import SEEDS, MODES, CONTROLS, rng
from life12 import LIFE, FIELDS


def ci(d, idx):
    x = d.mean(axis=1)
    return [float(x.mean()), *np.quantile(x[idx].mean(1), [0.025, 0.975]).tolist()]


def rate(mask, group):
    n = int(group.sum())
    a = int((mask & group).sum())
    return [a, n, a / n if n else None]


def stats_a(z, seed):
    idx = rng(seed, 124).integers(len(z["choice"]), size=(5000, len(z["choice"])))
    out = {}
    for mode, s in [("primary", slice(0, 4)), ("transfer", slice(4, 6))] + [
        (m, slice(i, i + 1)) for i, m in enumerate(MODES)
    ]:
        before = z["before"][:, s]
        after = z["after"][:, s]
        late = z["late"][:, s]
        pick = z["choice"][:, s]
        pred = z["detect"][:, s] > 0
        bad = before[..., 1] >= 1.05 * before[..., 0]
        good = before[..., 1] <= 0.95 * before[..., 0]
        old = pick == 0
        data = dict(
            n=pick.size,
            sensitivity=rate(pred, bad),
            specificity=rate(~pred, good),
            choices=np.bincount(pick.ravel(), minlength=3).tolist(),
            on_bad=np.bincount(pick[bad], minlength=3).tolist(),
            on_good=np.bincount(pick[good], minlength=3).tolist(),
            raw_repair_improves=rate(before[..., 2] < before[..., 1], bad),
            repair_beats_old=rate(before[..., 2] < before[..., 0], bad),
            corrected=rate(after[..., 3] < after[..., 1], bad),
            corrected_vs_restore=rate(after[..., 3] <= after[..., 0], bad),
            restore_beats_forget=rate(after[..., 0] < after[..., 6], old),
            restore_pair=after[old][:, [0, 6]].mean(0).tolist() if old.any() else None,
            before=before.mean((0, 1)).tolist(),
            contrasts={},
        )
        for label, x in (("after", after), ("late", late), ("past", z["past"][:, s])):
            data[label] = dict(zip(CONTROLS, x.mean((0, 1)).tolist()))
        for i, j in [(0, 3), (1, 3), (2, 3), (4, 3), (1, 2), (5, 4)]:
            data["contrasts"][CONTROLS[i] + "_minus_" + CONTROLS[j]] = ci(
                after[..., i] - after[..., j], idx
            )
        out[mode] = data
    a = out["primary"]
    if seed in SEEDS:
        checks = dict(
            detection=all(
                a[k][1] >= 30 and a[k][2] >= 0.7 for k in ("sensitivity", "specificity")
            ),
            immediate=all(
                a["after"]["learned"] <= 0.95 * a["after"][k]
                and a["contrasts"][k + "_minus_learned"][1] > 0
                for k in ("keep", "restore")
            ),
            delayed=all(
                a["late"]["learned"] <= a["late"][k] for k in ("keep", "restore")
            ),
        )
        out["checks"] = checks
        out["support"] = all(checks.values())
    return out


def stats_b(z, seed):
    idx = rng(seed, 125).integers(len(z["rows"]), size=(5000, len(z["rows"])))
    out = {}
    for mode, s in [("all", slice(None))] + [
        (m, slice(i, i + 1)) for i, m in enumerate(LIFE)
    ]:
        end = z["end"][:, s]
        rows = z["rows"][:, s]
        j = end[..., 0] + end[..., 1]
        data = {}
        for i, k in enumerate(GROUPS):
            r = rows[:, :, i]

            def field(name):
                return r[..., FIELDS.index(name)]

            valid = np.isfinite(field("action"))
            grew = field("action") == 3
            changed = valid & (field("action") != field("original"))
            loss = field("previous") == 0
            choices = field("choice")[grew].astype(int)
            data[k] = dict(
                mse=float(end[:, :, i, 0].mean()),
                cost=float(end[:, :, i, 1].mean()),
                J=float(j[:, :, i].mean()),
                records=float(end[:, :, i, 3].mean()),
                width=float(end[:, :, i, 4].mean()),
                growth=int(grew.sum()),
                lifetimes=int(grew.any(-1).sum()),
                choices=np.bincount(choices, minlength=3).tolist(),
                changed=int(changed.sum()),
                after_loss=rate(changed, loss),
                avoided_growth=int((changed & loss & (field("original") == 3)).sum()),
            )
        data["review_minus_adaptive"] = ci(j[..., 1] - j[..., 2], idx)
        data["keep_minus_review"] = ci(j[..., 0] - j[..., 1], idx)
        # Compare actual first growth before branching trajectories diverge.
        g = rows[:, :, :, :, 0] == 3
        first = g & (np.cumsum(g, axis=-1) == 1)
        for k in (1, 2):
            np.testing.assert_array_equal(first[:, :, 0], first[:, :, k])
        probe = z["review"][:, s, 2][first[:, :, 2]]
        first_mse = [rows[:, :, i, :, -1][first[:, :, i]] for i in range(3)]
        # Exploratory: does the forced-probe diagnosis transfer to voluntary growth?
        flagged = rows[:, :, 2, :, FIELDS.index("detect")][first[:, :, 2]] == 1
        harmful = probe[:, 1, 1] >= 1.05 * probe[:, 1, 0]
        helpful = probe[:, 1, 1] <= 0.95 * probe[:, 1, 0]
        data["first"] = dict(
            sensitivity=rate(flagged, harmful),
            specificity=rate(~flagged, helpful),
            improved=rate(first_mse[1] < first_mse[0], harmful),
            n=len(probe),
            post=[float(x.mean()) if len(x) else None for x in first_mse],
            pre=probe[:, 1].mean(0).tolist() if len(probe) else None,
        )
        out[mode] = data
    if seed in SEEDS:
        a = out["all"]
        out["support"] = (
            a["adaptive"]["after_loss"][0] >= 5 and a["review_minus_adaptive"][1] > 0
        )
    return out


def report():
    result = {}
    for name, fn in [("trial", stats_a), ("life", stats_b)]:
        data = []
        reports = {}
        for seed in SEEDS:
            with np.load(f"raw/{name}{seed}.npz") as z:
                part = {k: z[k] for k in z.files}
            data.append(part)
            reports[seed] = fn(part, seed)
        reports["pooled"] = fn(
            {k: np.concatenate([x[k] for x in data]) for k in part}, 12
        )
        result[name] = reports
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    Path("summary.json").write_text(report())
