"""14C. Paired role diagnostic. The agent sees no decomposed targets."""

import argparse
import json
from pathlib import Path
import numpy as np
from agent14 import Agent, Skill, rng, block
from lab14 import SEEDS, draw, command, schedule, grade, stack, orthogonal, pad
from measure14 import ci


def components(seed, t, laws, exam):
    x, y = exam
    r = rng(seed, 165, t, 0)
    r.normal(size=(176, 4))
    linear = x @ r.normal(0, 0.5, (4, 2))
    parts = []
    for k in laws:
        z = x @ orthogonal(rng(seed, 166, k), 4)
        parts.append(2.2 * (z[:, :2] * z[:, 2:]) @ orthogonal(r, 2))
    np.testing.assert_allclose(linear + parts[0] + parts[1], y, atol=1e-12)
    return np.array(parts)


def cosines(s, bank, x, parts):
    contributions = np.array(
        [block(x, bank[k]) @ s.c[4 + 4 * i : 8 + 4 * i] for i, k in enumerate(s.ids)]
    )

    def norm(a):
        v = a.reshape(2, -1)
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)

    return norm(contributions) @ norm(parts).T


def matched(c):
    return [0, 1] if c[0, 0] + c[1, 1] >= c[0, 1] + c[1, 0] else [1, 0]


def passes(c):
    j = matched(c)
    return all(
        c[i, j[i]] >= 0.8 and c[i, j[i]] - abs(c[i, 1 - j[i]]) >= 0.2 for i in range(2)
    )


def life(seed):
    a = Agent(seed)
    fixed = Agent(seed, "large").bank
    tasks = schedule(seed)
    tests = []
    logs = []
    for t, laws in enumerate(tasks):
        data, exam = draw(seed, t, laws, novel=t == 13)
        result = a.observe(*data, command(seed, t))
        s = result["skill"]
        m = result["merge"]
        logs.append(
            dict(
                ids=pad(np.array(s.ids, float), 2),
                made=a.history[-1]["created"],
                merge=m["pair"] + [m["out"], int(m["accept"])] if m else [-1] * 4,
                weights=result["fresh"]
                if a.history[-1]["created"]
                else np.full((8, 4), np.nan),
                merged=m["bank"][m["out"]]
                if m and m["accept"]
                else np.full((8, 4), np.nan),
                head=pad(s.c, 24),
            )
        )
        if len(laws) != 2 or t == 13:
            continue
        scores = [grade(a.skills[t], a.bank, exam)]
        for n in (2, 3):
            ref = Skill.fitted(*data, tuple(range(n)), fixed)
            scores.append(grade(ref, fixed, exam))
        pair = len(s.ids) == 2
        cos = np.full((2, 2, 2), np.nan)
        ok = [False, False]
        known = False
        if pair:
            assert not a.history[-1]["created"]
            random = {i: rng(seed, 169, t, i).normal(0, 0.7, (8, 4)) for i in range(2)}
            ctrl = Skill.fitted(*data, (0, 1), random)
            scores.append(grade(ctrl, random, exam))
            truth = components(seed, t, laws, exam)
            cos[0] = cosines(s, a.bank, exam[0], truth)
            cos[1] = cosines(ctrl, random, exam[0], truth)
            ok = [passes(c) for c in cos]
            j = matched(cos[0])
            known = all(
                any(
                    tasks[k] == (laws[j[i]],) and mod in skill.ids
                    for k, skill in enumerate(a.skills[:t])
                )
                for i, mod in enumerate(s.ids)
            )
        else:
            scores.append(np.nan)
        tests.append(dict(t=t, pair=pair, mse=scores, cos=cos, passed=ok, known=known))
    return stack(tests) | stack(logs)


def analyze(z, seed):
    idx = rng(seed, 170).integers(len(z["mse"]), size=(5000, len(z["mse"])))
    p = z["pair"]
    e = z["mse"]
    ok = z["passed"].astype(int)
    delta = ci((ok[:, :, 0] - ok[:, :, 1]).sum(1), idx, p.sum(1))
    fixed = [ci((e[:, :, k] - e[:, :, 0]).mean(1), idx) for k in (1, 2)]
    out = dict(
        episodes=int(p.size),
        pairs=int(p.sum()),
        both_prior=int(z["known"].sum()),
        both_prior_and_passed=int((z["known"] & z["passed"][:, :, 0]).sum()),
        passed=ok.sum((0, 1)).tolist(),
        rate=ok[p].mean(0).tolist(),
        rate_gain=delta,
        mse=e[:, :, :3].mean((0, 1)).tolist(),
        fixed_gain=fixed,
        pair_mse=e[p].mean(0).tolist(),
        random_gain=ci(np.nansum(e[:, :, 3] - e[:, :, 0], axis=1), idx, p.sum(1)),
    )
    if seed in SEEDS:
        out["support"] = (
            out["pairs"] >= 60
            and out["rate"][0] >= 0.60
            and delta[1] > 0
            and fixed[0][1] > 0
        )
    return out


def summary(folder):
    result = {}
    parts = []
    for seed in SEEDS:
        with np.load(folder / f"roles{seed}.npz") as f:
            data = {k: f[k] for k in f.files}
        result[seed] = analyze(data, seed)
        parts.append(data)
    result["pooled"] = analyze(
        {k: np.concatenate([z[k] for z in parts]) for k in parts[0]}, 14
    )
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    for seed in SEEDS:
        data = stack([life(seed + i) for i in range(6000, 6048)])
        p = args.folder / f"roles{seed}.npz"
        if args.verify:
            with np.load(p, allow_pickle=False) as z:
                assert set(z.files) == set(data)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, z[k], strict=True)
        else:
            with p.open("xb") as f:
                np.savez_compressed(f, **data)
        print(seed, len(data))
    text = summary(args.folder)
    p = args.folder / "summary.json"
    if args.verify:
        assert p.read_text() == text
    else:
        p.write_text(text)
