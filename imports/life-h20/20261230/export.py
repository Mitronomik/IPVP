"""Export one row per incident for the chosen policy. Node indices are zero-based."""
import csv
from pathlib import Path
import sys
import numpy as np


def rows(root):
    for panel in ("test", "confirm"):
        with np.load(Path(root) / (panel + ".npz"), allow_pickle=False) as d:
            data = dict(d)
        assert data["modes"][0] == "full"
        for i, h, t in np.ndindex(data["cause"].shape):
            k = i, h, t
            q = data["route"][k][0]
            p = data["prob"][k][0]
            action = data["action"][k][0]
            initial = data["loss"][k][0]
            final = data["loss"][k][action]
            fee = data["tariff"][i, t, q]
            total = final + fee + .00025 * (action != 0)
            yield (panel, *data["seeds"][i], data["width"][i], h, t, data["cause"][k],
                   data["target"][i, t], *data["alarm"][i, t], q, fee, p.argmax(),
                   p.max(), data["node"][k][0], action, initial, final, total, initial - total)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("panel seed line width history t cause potential_node rx ry q price diagnosis confidence proposed_node action mse_before mse_after J net_saving".split())
    writer.writerows(rows(sys.argv[1]))
