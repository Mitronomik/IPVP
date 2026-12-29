"""Descriptive follow-up. Neither labels nor external errors enter the routing updates."""

from pathlib import Path
import json
from collections import Counter
import numpy as np
from agent21 import Memory
from measure21 import lives, masks
from address21 import SEEDS, TEST, report as address_report, Router


def routing():
    assert address_report() == Path("address/summary.json").read_text()
    out = Counter()
    examples = []
    for s in SEEDS:
        for i in range(10):
            seed = s + 900 + i
            words = Memory.saved(s - 100000, i).words[:6]
            with np.load(f"address/route{seed}.npz") as f:
                p = f["mapping"]
                assert all(p != np.arange(6)) and len(set(p)) == 6
                agents = [Router() for _ in range(3)]
                first = int(f["onset"])
                base = f["base"]
                perms = f["permutation"]
                weights = f["weights"]
                train = f["train"]
                labels = f["labels"]
                test = f["test"]
                assert len(train) == first + 240 and len(test) == TEST
                for t, row in enumerate(train):
                    for j, k in enumerate((0, 2, 3)):
                        _, _, a, b, u, v, q = row[k]
                        assert a != b and a == agents[j].w[int(q)].argmax()
                        gain = np.clip(
                            (base[t] - np.array([u, v])) / max(base[t], 0.01), -1, 1
                        )
                        if j == 1:
                            gain = gain[perms[t]]
                        agents[j].update(int(q), [int(a), int(b)], gain)
                    if t % 10 == 9:
                        np.testing.assert_array_equal(
                            weights[t // 10], np.stack([a.w for a in agents])
                        )
                np.testing.assert_array_equal(
                    f["final"], np.stack([a.w for a in agents])
                )
                link = p[agents[0].w.argmax(1)]
                out["exact_links"] += int((link == np.arange(6)).sum())
                out["prefix_links"] += sum(
                    a != b and words[b].startswith(words[a]) for a, b in enumerate(link)
                )
                out["all_six"] += int((link == np.arange(6)).all())
                for key, row in zip(labels[-TEST:], test):
                    a = int(row[0, 2])
                    q = int(row[0, 6])
                    assert a == agents[0].w[q].argmax() and row[5, 2] == a
                    got = p[a]
                    assert row[0, 0] == (key == got)
                    if got == key:
                        out["exact"] += 1
                    elif words[got].startswith(words[key]):
                        out["longer"] += 1
                    else:
                        out["other"] += 1
                    if row[0, 1] < 0.02:
                        out["low_error"] += 1
                if len(examples) < 2:
                    examples.append(
                        dict(
                            seed=seed,
                            words=words,
                            permutation=p.tolist(),
                            retrieved=link.tolist(),
                        )
                    )
    return dict(counts={k: int(v) for k, v in out.items()}, examples=examples)


def diagnostics():
    rows = []
    for s in SEEDS:
        rows.extend(lives(Path("raw"), s, "fault"))
    result = {}
    for r in rows:
        mask = masks([r])
        for t, (a, b, j, k, broken, crossed) in enumerate(r["span"]):
            key = (
                "future_switch"
                if crossed
                else ("mixed_history" if a - r["cuts"][j] < 60 else "stable_window")
            )
            v = result.setdefault(key, Counter())
            v["n"] += 1
            for name, m in mask.items():
                v[name] += int(m[t])
            if mask["harm"][t]:
                v["audit_blocked"] += int(r["choices"][t, 5] == 0)
            if mask["help"][t]:
                v["audit_retained"] += int(
                    r["mse"][t, 0] - r["mse"][t, r["choices"][t, 5]] >= 0.02
                )
    return (
        json.dumps(dict(routing=routing(), timing=result), indent=2, allow_nan=False)
        + "\n"
    )


if __name__ == "__main__":
    path = Path("diagnostics.json")
    text = diagnostics()
    if path.exists():
        assert text == path.read_text()
    else:
        path.write_text(text)
    print(text)
