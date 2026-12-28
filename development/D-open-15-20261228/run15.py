"""Generate new series, or reproduce all arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from world15 import train, policy, SEEDS, MODES
from trial15 import series


def run(seed, folder, verify):
    net = train(seed)
    count = 0
    for name in ("train", *MODES):
        data = net if name == "train" else series(seed, name, policy(net))
        path = folder / f"{name}{seed}.npz"
        if verify:
            with np.load(path, allow_pickle=False) as z:
                assert set(z.files) == set(data)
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
