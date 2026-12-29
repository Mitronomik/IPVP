#!/usr/bin/env python3
"""Exploratory IPVP G weight perturbation on the original, reused evaluation panel.

Usage: python3 ipvp_gru_ptq_check.py /path/to/IPVP/research > results.json
Inputs: GRU-20.zip, weights.csv, paper/IPVP_GRU_package.zip.
No fitting, downloading, checkpoint modification or inference-time benchmarks.
A quantize/dequantize simulation on weight_hh_l0 only. All GRU math runs on CPU
in float32 and uses the frozen float64 refit_W for evaluation. This is not QAD.
The 10 contrasts are paired, with five initializations and a single common panel.
"""
import argparse
import csv
import hashlib
import io
import itertools
import json
import platform
import sys
import zipfile
from pathlib import Path

import torch
import numpy as np

DIGESTS = {
    "GRU-20.zip": "f17e31fef45ff1a19a76a8fc3d5781fdc03ee2b51f5e46fe512b2ae4e46be34e",
    "paper/IPVP_GRU_package.zip": "b48919b07907dfd459c0552578324148d1967aef49a03ce97515fb2b29627651",
    "weights.csv": "88705e7ed594d4c772c8240293a7d11efd8eb8fb5b8471555b01b816e97cdfa8",
}
SEEDS = (11, 23, 37, 41, 53)
ARMS = ("00", "10", "01", "11")
METHODS = (("fp32", 32, "none"), ("w8_row", 8, "row"), ("w4_row", 4, "row"),
           ("w8_tensor", 8, "tensor"), ("w4_tensor", 4, "tensor"))
MARGIN = 1e-4
BASE_TOL = 1e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(archive, name):
    return np.load(io.BytesIO(archive.read(name)), allow_pickle=False)


def perturb(weight, bits, granularity):
    if granularity == "none":
        return
    levels = 2 ** (bits - 1) - 1
    maxabs = (weight.abs().amax(dim=1, keepdim=True)
              if granularity == "row" else weight.abs().amax())
    scale = maxabs / levels
    require(bool(torch.all(scale > 0)), "Zero scale on the reference weights")
    weight.copy_(torch.round(weight / scale).clamp(-levels, levels) * scale)


def predict(g, y, readout):
    states = []
    for t in y.split(128):
        _, h = g(t[:, :44, :].contiguous())
        for j in range(44, 48):
            _, h = g(t[:, j:j+1, :].contiguous(), h)
        states.append(h[0].numpy())
    z = (np.column_stack([np.concatenate(states), np.ones(len(y))]) @ readout)[:, 0]
    return 1 / (1 + np.exp(-z))


def run(root):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)  # all initial GRU tensors are overwritten
    for name, digest in DIGESTS.items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
                f"Different snapshot or damaged input: {name}")
    configurations, pairs, summary = [], [], []
    base_err = []
    losses = {}
    with zipfile.ZipFile(root / "GRU-20.zip") as W, \
            zipfile.ZipFile(root / "paper/IPVP_GRU_package.zip") as P:
        with (root / "weights.csv").open(newline="", encoding="utf-8") as f:
            info = list(csv.DictReader(f))
        require(len(info) == len({row["name"] for row in info}) == 140, "manifest")
        for row in info:
            require(hashlib.sha256(W.read(row["name"])).hexdigest() == row["sha256"],
                    row["name"])
        x = array(P, "evidence/data/y.npy")
        q = array(P, "evidence/data/pstar.npy")
        require(x.shape == (1024, 48) and q.shape == (1024,), "test panel")
        y = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
        for arm, seed in itertools.product(ARMS, SEEDS):
            prefix = f"{arm}/seed-{seed}/"
            g = torch.nn.GRU(1, 8, batch_first=True).eval()
            weights = {key: torch.from_numpy(array(W, prefix + "gru." + key + ".npy"))
                       for key in g.state_dict()}
            readout = array(W, prefix + "refit_W.npy")
            require(readout.dtype == np.float64 and readout.shape == (9, 3), "refit_W")
            with array(P, f"evidence/data/{seed}-{arm}.npz") as original:
                p0 = original["p"]
            for method, bits, granularity in METHODS:
                g.load_state_dict(weights)
                perturb(g.weight_hh_l0, bits, granularity)
                p = predict(g, y, readout)
                require(p.shape == p0.shape == q.shape, "forecast length")
                loss = float(np.mean(abs(p - q)))
                losses[seed, arm, method] = loss
                max_error = float(np.max(abs(p - p0)))
                if method == "fp32":
                    base_err.append(max_error)
                    require(max_error <= BASE_TOL,
                            f"FP32 mismatch, seed={seed}, arm={arm}: {max_error}")
                configurations.append(dict(
                    seed=seed, arm=arm, method=method, J=loss,
                    delta_J_vs_fp32=loss - losses[seed, arm, "fp32"],
                    max_abs_delta_p_vs_published=max_error,
                ))
    for method, bits, granularity in METHODS:
        rows = [r for r in configurations if r["method"] == method]
        delta = [r["delta_J_vs_fp32"] for r in rows]
        contrasts = []
        for n, seed in itertools.product(("0", "1"), SEEDS):
            before = losses[seed, "0"+n, method]
            after = losses[seed, "1"+n, method]
            contrast = before - after
            contrasts.append(contrast)
            pairs.append(dict(
                method=method, seed=seed, N=int(n), J_0n=before, J_1n=after,
                advantage=contrast, above_G_margin=contrast > MARGIN,
            ))
        summary.append(dict(
            method=method, bits=bits, scale=granularity,
            median_J=float(np.median([r["J"] for r in rows])),
            median_delta_J_vs_fp32=float(np.median(delta)),
            max_delta_J_vs_fp32=max(delta), worse_than_fp32=sum(d > 0 for d in delta),
            paired_wins=sum(d > MARGIN for d in contrasts),
            min_advantage=min(contrasts), max_advantage=max(contrasts),
        ))
    return dict(
        scope="Exploratory sensitivity on the reused G panel, not an independent replication",
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      torch=str(torch.__version__), system=platform.system(),
                      machine=platform.machine()),
        input_sha256=DIGESTS, verified_weight_tensors=len(info),
        baseline_max_abs_delta_p=max(base_err), baseline_tolerance=BASE_TOL,
        baseline_forecasts=len(base_err)*len(y), margin_G=MARGIN,
        summary=summary, paired_contrasts=pairs, configurations=configurations,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("research", type=Path)
    json.dump(run(parser.parse_args().research), sys.stdout, indent=2, allow_nan=False)
    print()

