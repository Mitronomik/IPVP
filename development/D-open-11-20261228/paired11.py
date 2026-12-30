"""11B. Fresh paired replication after mixed-world failure of 11A."""

import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np
from agent11 import KEYS, PRICE, load_net, decide, rng
from world11 import SEEDS, MODES, train, setup, forks, sampler, N

CONDITIONS = MODES[:5] + ("mixed", "mixed_novel")


def rollout(s, mode, sample, policy):
    agent, answers, exam = setup(s, mode, sample, policy)
    # decision, query, width, four external branch losses and four logits
    log = np.full((3, 11), np.nan)
    while not agent.done:
        f, j = agent.inspect()
        a, scores = decide(policy, f)
        vals = forks(agent, j, answers, exam)
        agent.apply(a, j, answers.__getitem__)
        log[len(agent.history) - 1] = [
            *agent.history[-1],
            agent.model.core.n,
            *vals,
            *scores,
        ]
    return log


def run(seed, folder, verify):
    sample = sampler(seed)
    net = train(seed, include_mixed=True)
    policies = [load_net(f"raw/policy{seed}.npz"), {k: net[k] for k in KEYS}]
    log = np.array(
        [
            [[rollout(s, mode, sample, p) for p in policies] for mode in CONDITIONS]
            for s in range(seed + 6000, seed + 6000 + N)
        ]
    )
    # Avoid duplicating unchanged training records from A. Save the exact differences.
    changed = np.arange(1536) % 6 == 5
    with np.load(f"raw/policy{seed}.npz") as original:
        for key in ("features", "queries", "mse", "labels"):
            mask = np.repeat(changed, 2)
            np.testing.assert_array_equal(net[key][~mask], original[key][~mask])
            net[key] = net[key][mask]
        np.testing.assert_array_equal(net["steps"], original["steps"])
    net["log"] = log
    path = folder / f"paired{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as old:
            assert set(old.files) == set(net)
            for k, v in net.items():
                np.testing.assert_array_equal(v, old[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **net)
    print("verified" if verify else "created", path, len(net), flush=True)


def analysis(log, seed):
    idx = rng(seed, 118).integers(len(log), size=(5000, len(log)))
    report = {}
    for mode, s in [("primary", slice(0, 5))] + [
        (m, slice(i, i + 1)) for i, m in enumerate(CONDITIONS)
    ]:
        sub = log[:, s]
        a = np.nan_to_num(sub[..., 0]).astype(int)
        cost = PRICE[a].cumsum(-1)
        err = np.take_along_axis(sub[..., 3:7], a[..., None], axis=-1)[..., 0]
        for j in (1, 2):
            err[..., j] = np.where(np.isnan(err[..., j]), err[..., j - 1], err[..., j])
        J = err + cost
        delta = (J[:, :, 0, -1] - J[:, :, 1, -1]).mean(1)
        action = a[:, :, :, 0]
        best = (sub[:, :, :, 0, 3:7] + PRICE).argmin(-1)
        np.testing.assert_array_equal(sub[:, :, 0, 0, 3:7], sub[:, :, 1, 0, 3:7])
        means = J.mean((0, 1))
        report[mode] = dict(
            J=means.tolist(),
            mse=err.mean((0, 1)).tolist(),
            first_accuracy=(action == best).mean((0, 1)).tolist(),
            first_counts=[
                np.bincount(action[:, :, i].ravel(), minlength=4).tolist()
                for i in range(2)
            ],
            sequences=[
                dict(
                    Counter("".join(map(str, row)) for row in a[:, :, i].reshape(-1, 3))
                )
                for i in range(2)
            ],
            gain=1 - means[1, -1] / means[0, -1],
            delta=[delta.mean(), *np.quantile(delta[idx].mean(1), [0.025, 0.975])],
        )
    if seed in SEEDS:

        def passes(m):
            return bool(report[m]["gain"] >= 0.20 and report[m]["delta"][1] > 0)

        report["support"] = bool(passes("mixed") and report["primary"]["gain"] >= -0.05)
        report["transfer"] = report["support"] and passes("mixed_novel")
    return report


def summary(folder):
    all_logs = []
    out = {}
    for seed in SEEDS:
        with np.load(folder / f"paired{seed}.npz") as f:
            log = f["log"]
            all_logs.append(log)
            out[seed] = analysis(log, seed)
    out["pooled"] = analysis(np.concatenate(all_logs), 112)
    return json.dumps(out, indent=2, allow_nan=False) + "\n"


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, seed, args.folder, args.verify) for seed in SEEDS]
        for j in jobs:
            j.result()
    data = summary(args.folder)
    p = args.folder / "summary.json"
    if args.verify:
        assert data == p.read_text()
    else:
        p.write_text(data)
