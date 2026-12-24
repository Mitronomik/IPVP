#!/usr/bin/env python3
"""Exact toy benchmarks for IPVP / ИПВП v0.2 candidate profiles.

This script does not claim to measure consciousness. It tests two mathematical
objects proposed after the v0.1 red-team review:

1. Causal memory volume M(T), in bits, for deterministic binary linear systems
   x_{t+1} = A x_t over GF(2). Under a uniform intervention over reachable
   initial states, M(T) = rank_GF2(A^T).

2. A balanced reciprocal cohesion profile G(rho, T). For each bipartition
   A|B whose two sides each carry at least rho of the variables, it computes
   what fraction of each side's interventionally distinguishable initial bits
   can be recovered from the other side's trajectory within horizon T. G is
   the weakest such balanced reciprocal cut.

The benchmark also prints the passive-recorder counterexample: observational
mutual information can be high for a recorder of an AR(1) environment, while
its interventional self-memory is exactly zero.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def gf2_rank(matrix: np.ndarray) -> int:
    """Rank of a binary matrix over GF(2)."""
    a = np.asarray(matrix, dtype=np.uint8).copy() % 2
    rows, cols = a.shape
    rank = 0
    for col in range(cols):
        pivot = next((r for r in range(rank, rows) if a[r, col]), None)
        if pivot is None:
            continue
        if pivot != rank:
            a[[rank, pivot]] = a[[pivot, rank]]
        for row in range(rows):
            if row != rank and a[row, col]:
                a[row] ^= a[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def gf2_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a @ b) % 2


def gf2_power(a: np.ndarray, exponent: int) -> np.ndarray:
    if exponent < 0:
        raise ValueError("exponent must be non-negative")
    n = a.shape[0]
    result = np.eye(n, dtype=np.uint8)
    base = np.asarray(a, dtype=np.uint8) % 2
    power = exponent
    while power:
        if power & 1:
            result = gf2_matmul(result, base)
        base = gf2_matmul(base, base)
        power >>= 1
    return result


def ring_shift(n: int) -> np.ndarray:
    """Directed recurrent ring: bit i moves to i+1 modulo n."""
    if n < 2:
        raise ValueError("n must be at least 2")
    a = np.zeros((n, n), dtype=np.uint8)
    for i in range(n):
        a[(i + 1) % n, i] = 1
    return a


def two_independent_rings(n: int) -> np.ndarray:
    """Block-diagonal union of two independent recurrent rings."""
    if n < 4 or n % 2:
        raise ValueError("n must be even and at least 4")
    half = n // 2
    a = np.zeros((n, n), dtype=np.uint8)
    a[:half, :half] = ring_shift(half)
    a[half:, half:] = ring_shift(half)
    return a


def observability_matrix(a: np.ndarray, target: Sequence[int], horizon: int) -> np.ndarray:
    """Stack P_target A^t for t=1..horizon."""
    if horizon < 1:
        raise ValueError("horizon must be positive")
    n = a.shape[0]
    blocks = []
    for t in range(1, horizon + 1):
        at = gf2_power(a, t)
        blocks.append(at[np.ix_(list(target), range(n))])
    return np.vstack(blocks)


def causal_memory_bits(a: np.ndarray, horizon: int) -> int:
    """Endpoint causal memory capacity C(X_0 -> X_T), in bits."""
    return gf2_rank(gf2_power(a, horizon))


def directed_cross_capacity_bits(
    a: np.ndarray,
    source: Sequence[int],
    target: Sequence[int],
    horizon: int,
) -> int:
    """I_do(source_0; target_1:T | complement/source fixed), for GF(2) systems.

    For a deterministic linear system with independent uniform interventions,
    this conditional information equals a rank difference.
    """
    n = a.shape[0]
    source_set = set(source)
    non_source = [i for i in range(n) if i not in source_set]
    obs = observability_matrix(a, target, horizon)
    return gf2_rank(obs) - gf2_rank(obs[:, non_source])


def cut_reciprocal_fraction(a: np.ndarray, part_a: Sequence[int], horizon: int) -> float:
    """Reciprocal fraction of each side's initial bits reaching the other side."""
    n = a.shape[0]
    set_a = set(part_a)
    part_b = [i for i in range(n) if i not in set_a]
    j_ab = directed_cross_capacity_bits(a, list(part_a), part_b, horizon)
    j_ba = directed_cross_capacity_bits(a, part_b, list(part_a), horizon)
    return min(j_ab / len(part_a), j_ba / len(part_b))


def canonical_bipartitions(n: int) -> Iterable[list[int]]:
    """Yield each non-trivial bipartition once."""
    full = (1 << n) - 1
    for mask in range(1, full):
        complement = full ^ mask
        if mask > complement:
            continue
        yield [i for i in range(n) if (mask >> i) & 1]


def balanced_cohesion(a: np.ndarray, rho: float, horizon: int) -> float:
    """Weakest reciprocal cut among rho-balanced bipartitions."""
    if not (0 < rho <= 0.5):
        raise ValueError("rho must be in (0, 0.5]")
    n = a.shape[0]
    values = []
    for part_a in canonical_bipartitions(n):
        part_b_size = n - len(part_a)
        if min(len(part_a), part_b_size) + 1e-12 < rho * n:
            continue
        values.append(cut_reciprocal_fraction(a, part_a, horizon))
    if not values:
        raise RuntimeError("no eligible bipartitions")
    return min(values)


def passive_recorder_observational_mi(alpha: float) -> float:
    """I(E_{t-1}; E_t) for a stationary unit-variance Gaussian AR(1)."""
    if not (-1 < alpha < 1):
        raise ValueError("alpha must be strictly between -1 and 1")
    return -0.5 * math.log2(1.0 - alpha * alpha)


def run_benchmarks(ns: Sequence[int], rho: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for n in ns:
        systems = {"ring": ring_shift(n)}
        if n >= 4 and n % 2 == 0:
            systems["two_independent_rings"] = two_independent_rings(n)

        horizons = sorted({1, max(1, n // 2), n})
        for name, matrix in systems.items():
            for horizon in horizons:
                rows.append(
                    {
                        "n": n,
                        "system": name,
                        "horizon_T": horizon,
                        "causal_memory_bits": causal_memory_bits(matrix, horizon),
                        "balanced_cohesion": balanced_cohesion(matrix, rho, horizon),
                        "rho": rho,
                    }
                )
    return rows


def write_csv(rows: Sequence[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rho", type=float, default=0.5, help="balance fraction in (0, 0.5]")
    parser.add_argument("--csv", type=Path, default=Path("ipvp_v02_benchmark.csv"))
    args = parser.parse_args()

    rows = run_benchmarks(ns=(2, 4, 8, 12), rho=args.rho)
    write_csv(rows, args.csv)

    print("Exact GF(2) benchmarks")
    print("n  system                  T   M_bits   G(rho,T)")
    for row in rows:
        print(
            f"{row['n']:>2} "
            f"{str(row['system']):<23} "
            f"{row['horizon_T']:>2} "
            f"{row['causal_memory_bits']:>8} "
            f"{float(row['balanced_cohesion']):>10.6f}"
        )

    alpha = 0.9
    observational = passive_recorder_observational_mi(alpha)
    print("\nPassive recorder of Gaussian AR(1) environment")
    print(f"alpha = {alpha}")
    print(f"observational I(Y_t;Y_t+1) = {observational:.6f} bits")
    print("interventional self-memory C(do(Y_t) -> Y_t+1) = 0 bits")

    # Regression checks for the intended counterexamples.
    for n in (2, 4, 8, 12):
        ring = ring_shift(n)
        assert causal_memory_bits(ring, 1) == n
        expected_short = 2.0 / n
        assert math.isclose(balanced_cohesion(ring, 0.5, 1), expected_short)
        assert math.isclose(balanced_cohesion(ring, 0.5, max(1, n // 2)), 1.0)
        if n >= 4:
            blocks = two_independent_rings(n)
            assert math.isclose(balanced_cohesion(blocks, 0.5, n), 0.0)

    print(f"\nCSV written to: {args.csv.resolve()}")
    print("All regression checks passed.")


if __name__ == "__main__":
    main()
