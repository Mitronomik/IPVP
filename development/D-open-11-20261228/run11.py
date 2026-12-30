"""Generate or check archives. One deterministic worker per training seed."""

from pathlib import Path
import argparse
import numpy as np
from agent11 import KEYS
from world11 import SEEDS, train, test


def run(seed, folder, verify=False):
    count = 0
    net = train(seed)
    for name in ("policy", "trial"):
        data = net if name == "policy" else test(seed, {k: net[k] for k in KEYS})
        p = folder / f"{name}{seed}.npz"
        if verify:
            with np.load(p, allow_pickle=False) as z:
                assert set(z.files) == set(data)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, z[k], strict=True)
                    count += 1
        else:
            with p.open("xb") as f:
                np.savez_compressed(f, **data)
    print(seed, "verified" if verify else "created", count, flush=True)


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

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
