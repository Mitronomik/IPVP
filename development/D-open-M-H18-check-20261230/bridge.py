"""Imports and read-only initialization of the published Open 34 stack."""

import sys
from pathlib import Path

import numpy as np

PARENT = Path(__file__).resolve().parents[1] / "D-open-34-20261229"
sys.path.insert(0, str(PARENT))
import agent34 as original  # noqa: E402
import trials34 as trials  # noqa: E402
from memory34 import Memory as Live34  # noqa: E402, F401


def parent_args(seed):
    if seed not in original.JOBS:
        raise ValueError("Unknown Open 34 lineage")
    with np.load(PARENT / "raw" / f"life{seed}.npz", allow_pickle=False) as archive:
        args, net, search = trials.args_for(seed, archive)
    return original.Review("review", *args), net, search
