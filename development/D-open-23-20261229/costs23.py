"""Stored weights and effective capacity, excluding shared world programs and simulator."""

import csv
import sys
import numpy as np
from trial23 import PATHS, METHODS, JOBS

w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(
    [
        "seed",
        "path",
        "method",
        "reads",
        "logged_matrices",
        "accessible_matrices",
        "accessible_coefficients",
        "fixed_hidden_coefficients",
        "trained_head_coefficients",
        "covariance_cells",
        "matrix_allocations",
        "plastic_matrix_coefficients_end",
    ]
)
for seed, _, _ in JOBS:
    with np.load(f"raw/life{seed}.npz") as f:
        n = int(f["cuts"][-1])
        for r, path in enumerate(PATHS):
            for j, name in enumerate(METHODS):
                suffix = f"{r}_{j}"
                stored = len(f["maps" + suffix])
                visible = len(f["pool" + suffix])
                if name == "continuous":
                    visible = 1
                learned = name in ("full", "single", "random", "neural13")
                plastic = j >= 4 or f["sealed" + suffix][-1] < 0
                w.writerow(
                    [
                        seed,
                        path,
                        name,
                        n * 2,
                        stored,
                        visible,
                        visible * 36,
                        128 if learned else 0,
                        24 if learned else 0,
                        576 if learned else 0,
                        stored - (1 if j < 4 else 2),
                        36 if plastic else 0,
                    ]
                )
