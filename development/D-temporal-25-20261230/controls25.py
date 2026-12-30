"""Post hoc controls: fixed questions and wrong diagnoses after a correct switch."""
from pathlib import Path
import sys
import numpy as np
from scipy import stats


def report(label, values):
    ci = stats.ttest_1samp(values, 0).confidence_interval()
    print(f"{label}: mean {np.mean(values):.8f}, unadjusted 95% CI [{ci.low:.8f}, {ci.high:.8f}]")


def main(life, results):
    for start, panel in enumerate(("test", "confirm"), 1):
        with np.load(life/(panel+".npz"), allow_pickle=False) as src:
            d = dict(src)
        with np.load(results/(panel+".npz"), allow_pickle=False) as src:
            frequency = src["success"].mean((1, 2))
        costs = d["J"].mean((1, 2))
        v = d["verdict"]
        print(panel, "exploratory controls, 128 lines")
        for t in (start, 4):
            observed = v[:, 2:8, t, 0] == d["fault"][:, 2:8, t]
            print("full at step", t, "correct", observed.sum(), "/", observed.size)
        for k in (0, 1, 3, 4, 5):
            name = d["modes"][k]
            accuracy = (v[:, 2:8, 4, k] == d["fault"][:, 2:8, 4]).reshape(128, 3, 2)
            physical = accuracy[:, 2].mean(1)
            print(name, "complete", int(frequency[:, k].sum()*4), "of 512, J", round(costs[:, k].mean(), 8),
                  "recall step 4", accuracy.mean((0, 2)).tolist())
            if k in (3, 4, 5):
                report("full minus "+name+" joint", frequency[:, 0]-frequency[:, k])
                report("full minus "+name+" J", costs[:, 0]-costs[:, k])
                target = (v[:, 6:8, 4, 0] == 3).mean(1)
                report("full minus "+name+" physical recall at 4", target-physical)
        for w in (8, 10):
            actual = d["fault"][:, w:w+2, 6]
            assert np.array_equal(actual, d["fault"][:, w:w+2, 7])
            step7 = v[:, w:w+2, 7, 0]
            switched = v[:, w:w+2, 6, 0] == actual
            print("step 7 labels, truth", actual[0, 0], "all", np.bincount(step7.ravel(), minlength=4).tolist(),
                  "after correct switch on 6", np.bincount(step7[switched], minlength=4).tolist())


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
