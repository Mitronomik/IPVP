"""Post hoc check of which pairs remained observationally identical after the second purchase."""
import csv
from pathlib import Path
import sys
import numpy as np


def describe(root):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["panel", "first", "second", "choice", "pairs", "same_reply", "same_post", "same_action"])
    for panel, t in (("test", 1), ("confirm", 2)):
        with np.load(root / (panel+".npz"), allow_pickle=False) as data:
            d = dict(data)
        for w, v in ((2, 4), (2, 6), (4, 6)):
            def read(field, i):
                return d[field][:, i:i+2, t]
            q = read("check", w)[..., 0]
            np.testing.assert_array_equal(q, read("check", v)[..., 0])
            first, second = [d["worlds"][i][:-1] for i in (w, v)]
            a, b = [np.take_along_axis(read("answer", i), q[..., None], axis=-1)[..., 0] for i in (w, v)]
            post = (read("post", w) == read("post", v)).all(axis=-1)
            action = read("action", w)[..., 0] == read("action", v)[..., 0]
            assert ((a != b) | (post & action)).all()
            for code, name in enumerate(("repeat", "archive", "current")):
                mask = q == code
                out.writerow([panel, first, second, name, mask.sum(), (mask & (a == b)).sum(),
                              (mask & post).sum(), (mask & action).sum()])


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit("python3 -B distinguish25.py LIFE_RESULTS > distinguish.csv")
    describe(Path(sys.argv[1]))
