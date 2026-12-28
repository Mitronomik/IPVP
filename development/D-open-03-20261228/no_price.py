"""Descriptive sensitivity only. Same input episodes, same initial seeds."""

import json
from pathlib import Path
import sys
import numpy as np
from experiment import learn, infer, decide
from analyze import ci, accuracy


def generate(emit):
    for rep in [1, 2]:
        with np.load(f"raw/{rep}-train.npz") as train:
            state = learn(
                train["features"], train["future"], 800 + rep, prices=np.zeros(4)
            )
        for tag in "IT":
            with np.load(f"raw/{rep}-{tag}.npz") as f:
                p = infer(state, f["features"])
                ask, a = decide(p)
                state[tag + "_prob"] = p
                state[tag + "_ask"] = ask
                state[tag + "_active"] = a
        emit(f"free{rep}", state)


def summarize():
    summary = {}
    for rep in (1, 2):
        with np.load(f"raw/free{rep}.npz") as state:
            y = np.arange(len(state["winner"])) % 4
            summary[f"train{rep}"] = accuracy(y, state["winner"])
            for tag in "IT":
                with np.load(f"raw/{rep}-{tag}.npz") as f:
                    exam = f["exam"][:, 1:]
                    idx = np.arange(len(exam))
                    y = idx % 4
                    baseline = f["active"].argmax(1)
                    free = state[tag + "_active"].argmax(1)
                    rule = f["local"][:, 1:, 2].argmin(1)
                    d = accuracy(y, free)
                    d["queries"] = int(state[tag + "_ask"].sum())
                    d["mse"] = ci(exam[idx, free])
                    for name, other in [("original", baseline), ("rule_free", rule)]:
                        d[name + "_accuracy_delta"] = ci(
                            (free == y).astype(float) - (other == y)
                        )
                        d[name + "_mse_delta"] = ci(exam[idx, free] - exam[idx, other])
                    summary[str(rep) + tag] = d
    summary["sensitive"] = all(
        summary[k]["original_accuracy_delta"][0] <= -0.1 for k in ("1I", "2I")
    )
    print(summary)
    Path("free_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if "--run" in sys.argv:

        def save(key, log):
            with open(f"raw/{key}.npz", "xb") as f:
                np.savez_compressed(f, **log)

        generate(save)
    summarize()
