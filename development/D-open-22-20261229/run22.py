import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from trial22 import SEEDS, life, library


def run(folder, s, i, verify):
    seed = s + 100 + i
    z = life(seed, library(s, i))
    path = folder / f"life{seed}.npz"
    if verify:
        with np.load(path, allow_pickle=False) as f:
            assert set(z) == set(f.files)
            for k, v in z.items():
                np.testing.assert_array_equal(v, f[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **z)
    print(path, len(z), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(4) as pool:
        jobs = [
            pool.submit(run, args.folder, s, i, args.verify)
            for s in SEEDS
            for i in range(10)
        ]
        for j in jobs:
            j.result()
