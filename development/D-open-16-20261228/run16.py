import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from world16 import SEEDS, MODES, train, policy
from trial16 import series


def run(folder, seed, verify):
    net = train(seed)
    for mode in ("train", *MODES):
        z = net if mode == "train" else series(seed, mode, policy(net))
        path = folder / f"{mode}{seed}.npz"
        if verify:
            with np.load(path, allow_pickle=False) as f:
                assert set(z) == set(f.files)
                for k, v in z.items():
                    np.testing.assert_array_equal(v, f[k], strict=True)
        else:
            with path.open("xb") as f:
                np.savez_compressed(f, **z)
        print(path, len(z), "verified" if verify else "created", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if not args.verify:
        args.folder.mkdir(exist_ok=False)
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run, args.folder, s, args.verify) for s in SEEDS]
        for j in jobs:
            j.result()
