"""Write new archives or exactly reproduce published arrays."""

from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from lab14 import SEEDS, run_a, run_b


def run(seed, folder, verify):
    count = 0
    for name, fn in [("pair", run_b), ("life", run_a)]:
        path = folder / f"{name}{seed}.npz"
        data = fn(seed)
        if verify:
            with np.load(path, allow_pickle=False) as z:
                assert set(data) == set(z.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, z[k], strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **data)
        count += len(data)
        print("verified" if verify else "created", path, count, flush=True)


if __name__ == "__main__":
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
