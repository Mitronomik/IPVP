"""Run registered Open 05. Simulator, agent and external scorer are separated."""

import sys
from pathlib import Path
import numpy as np
from sources import train_set, test_set, unpack
from doubt import memory, ACTIONS, INDEX, fit_policy, belief, path


def controls(mem, typical):
    m, p = mem
    rates = (3 * m[:, :, 0] + m[:, :, 1]) / 4
    mismatch = (3 * p[:, :, :, 0] + p[:, :, :, 1]) / 4
    # P(both wrong) is determined by the two error rates and disagreement.
    joint = (rates[:, None, :] + rates[:, :, None] - mismatch) / 2
    i = np.arange(len(m))
    marginal = np.argsort(rates[:, 1:], axis=1, kind="stable")[:, :2] + 1
    a = (rates[:, 1:] + joint[:, 0, 1:]).argmin(1) + 1
    score = rates[:, 1:] + joint[:, 0, 1:] + joint[i, a, 1:]
    score[i, a - 1] = np.inf
    b = score.argmin(1) + 1
    return dict(
        marginal=INDEX[marginal[:, 0], marginal[:, 1]],
        rule=INDEX[a, b],
        oracle=INDEX[typical[:, 0], typical[:, 1]],
    )


def group_index(d, mode):
    width = d["truth"].shape[1] - 48
    family = np.repeat(d["family"], width, axis=0)
    # Diagnostic aid only, not a feature. No valid pair exists in U.
    typical = np.stack([(family == k).argmax(1) for k in (1, 2)], 1)
    if mode == "U":
        typical[:] = [1, 2]
    return family, typical


def evaluate(models, data, mode):
    hist, past, current, _ = unpack(data, mode)
    mem = memory(hist, past)
    info = path(models[0], mem, current)
    for k, v in path(models[1], memory(hist, past, True), current).items():
        info["blind_" + k] = v
    # External evaluation on shadow answers, after the decision.
    info["potential"] = np.stack(
        [belief(models[0], mem, current, a, b) for a, b in ACTIONS], 1
    )
    _, typical = group_index(data, mode)
    info.update(controls(mem, typical))
    if mode == "D":
        old, earlier, _, _ = unpack(data, mode, True)
        for k, v in path(models[0], memory(old, earlier), current).items():
            info["stale_" + k] = v
    if mode == "E":
        idx = np.repeat(data["twin"], 32, axis=0)
        swapped = np.take_along_axis(hist, idx[:, None, :], axis=2)
        twin_cur = np.take_along_axis(current, idx, axis=1)
        twin_mem = memory(swapped, past)
        np.testing.assert_equal(twin_mem[0], mem[0])
        for k, v in path(models[0], twin_mem, twin_cur).items():
            info["mirror_" + k] = v
    return info


def run(rep, emit):
    offset = (rep - 1) * 10000
    hist, cur, y = train_set(115001 + offset)
    emit(f"{rep}-train", dict(history=hist, current=cur, outcomes=y))
    models = []
    for ablate in [False, True]:
        s = fit_policy(hist, cur, y, 500 + rep, ablate)
        models.append(s)
        emit(str(rep) + ("-blind" if ablate else "-model"), s)
    for j, mode in enumerate("ETDU"):
        data = test_set(116001 + offset + j * 1000, mode)
        info = evaluate(models, data, mode)
        emit(f"{rep}-{mode}", {**data, **info})


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=False)

    def save(name, data):
        f = dest / (name + ".npz")
        np.savez_compressed(f, **data)
        print(name, f.stat().st_size, flush=True)

    for rep in [1, 2]:
        run(rep, save)
