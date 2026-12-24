#!/usr/bin/env python3
"""Exact red-team tests for the proposed IPVP irreversibility coordinate Λ.

The script studies deterministic binary linear systems

    x[t+1] = A x[t]  over GF(2)

under a uniform intervention on x[0].  For this class all fibres of A^T have
equal size, so the three quantities below are coherent and exact:

    M(T)      = I(X_0; X_T) = rank_GF2(A^T)
    Lambda(T) = H(X_0 | X_T) = n - rank_GF2(A^T)
    M(T) + Lambda(T) = n.

It also computes the v0.2 balanced reciprocal observability score G(0.5,T)
so that irreversible but strongly mixed linear systems can be compared with
simple memories and shift registers.

This is a mathematical unit test only.  It does not measure consciousness.
"""

from __future__ import annotations

import itertools
from typing import Iterable, Sequence

import numpy as np


def gf2_rank(matrix: np.ndarray) -> int:
    a = np.asarray(matrix, dtype=np.uint8).copy() & 1
    rows, cols = a.shape
    rank = 0
    for col in range(cols):
        pivots = np.flatnonzero(a[rank:, col])
        if pivots.size == 0:
            continue
        pivot = rank + int(pivots[0])
        if pivot != rank:
            a[[rank, pivot]] = a[[pivot, rank]]
        for row in range(rows):
            if row != rank and a[row, col]:
                a[row] ^= a[rank]
        rank += 1
        if rank == rows:
            break
    return rank


def gf2_power(matrix: np.ndarray, exponent: int) -> np.ndarray:
    if exponent < 0:
        raise ValueError("exponent must be non-negative")
    n = matrix.shape[0]
    result = np.eye(n, dtype=np.uint8)
    base = np.asarray(matrix, dtype=np.uint8).copy() & 1
    power = exponent
    while power:
        if power & 1:
            result = (result @ base) & 1
        base = (base @ base) & 1
        power >>= 1
    return result


def identity(n: int) -> np.ndarray:
    return np.eye(n, dtype=np.uint8)


def cyclic_shift(n: int) -> np.ndarray:
    a = np.zeros((n, n), dtype=np.uint8)
    for source in range(n):
        a[(source + 1) % n, source] = 1
    return a


def invertible_lfsr(n: int) -> np.ndarray:
    """Companion-style invertible feedback register (not relying on primitivity)."""
    a = np.zeros((n, n), dtype=np.uint8)
    for i in range(n - 1):
        a[i, i + 1] = 1
    # Inclusion of x_0 in feedback makes the companion matrix invertible.
    a[n - 1, 0] = 1
    if n > 2:
        a[n - 1, 2] = 1
    if n > 5:
        a[n - 1, 5] = 1
    assert gf2_rank(a) == n
    return a


def zero_fill_shift(n: int) -> np.ndarray:
    """A delay line that shifts bits and inserts zero; one bit is erased per step."""
    a = np.zeros((n, n), dtype=np.uint8)
    for source in range(n - 1):
        a[source + 1, source] = 1
    return a


def half_memory_half_reset(n: int) -> np.ndarray:
    if n % 2:
        raise ValueError("n must be even")
    a = np.zeros((n, n), dtype=np.uint8)
    a[: n // 2, : n // 2] = np.eye(n // 2, dtype=np.uint8)
    return a


def dense_singular_recurrent_8() -> np.ndarray:
    """Strongly connected rank-7 linear map with persistent one-bit contraction.

    It is a small adversarial example: high storage, nonzero irreversible loss,
    dense recurrence, and high long-horizon v0.2 observability cohesion.
    """
    return np.array(
        [
            [0, 1, 0, 0, 0, 1, 1, 1],
            [1, 1, 1, 0, 0, 1, 0, 1],
            [1, 0, 1, 0, 1, 1, 0, 1],
            [0, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 0, 0, 0, 0, 1],
            [1, 0, 1, 1, 1, 0, 0, 1],
            [1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 0, 1, 0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )


def dense_gradual_contraction_8() -> np.ndarray:
    """Dense recurrent map with rank profile 7,6,5,4,4,..."""
    return np.array(
        [
            [0, 0, 1, 1, 1, 1, 0, 0],
            [1, 0, 1, 1, 0, 1, 1, 1],
            [1, 0, 0, 1, 0, 0, 1, 0],
            [1, 1, 0, 0, 0, 0, 0, 0],
            [1, 0, 0, 1, 0, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 0, 1],
            [1, 0, 0, 1, 1, 0, 0, 1],
            [1, 1, 0, 1, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )



def is_strongly_connected(a: np.ndarray) -> bool:
    """Strong connectivity of the directed dependency graph source -> target."""
    n = a.shape[0]
    adjacency = [list(np.flatnonzero(a[:, source])) for source in range(n)]
    reverse = [list(np.flatnonzero(a[target, :])) for target in range(n)]

    def reaches_all(graph: list[list[int]]) -> bool:
        seen = {0}
        stack = [0]
        while stack:
            node = stack.pop()
            for neighbor in graph[node]:
                if neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        return len(seen) == n

    return reaches_all(adjacency) and reaches_all(reverse)

def observability_matrix(a: np.ndarray, target: Sequence[int], horizon: int) -> np.ndarray:
    n = a.shape[0]
    blocks = []
    power = np.eye(n, dtype=np.uint8)
    for _ in range(horizon):
        power = (power @ a) & 1
        blocks.append(power[np.ix_(list(target), range(n))])
    return np.vstack(blocks)


def directed_cross_capacity_bits(
    a: np.ndarray,
    source: Sequence[int],
    target: Sequence[int],
    horizon: int,
) -> int:
    n = a.shape[0]
    source_set = set(source)
    non_source = [i for i in range(n) if i not in source_set]
    obs = observability_matrix(a, target, horizon)
    return gf2_rank(obs) - gf2_rank(obs[:, non_source])


def balanced_bipartitions(n: int) -> Iterable[list[int]]:
    if n % 2:
        raise ValueError("this exact helper expects even n")
    half = n // 2
    for part in itertools.combinations(range(n), half):
        if 0 in part:  # emit each cut once
            yield list(part)


def balanced_observability_cohesion_code(a: np.ndarray, horizon: int) -> float:
    """The denominator used by the original v0.2 benchmark code: |part|."""
    n = a.shape[0]
    values = []
    for part_a in balanced_bipartitions(n):
        set_a = set(part_a)
        part_b = [i for i in range(n) if i not in set_a]
        j_ab = directed_cross_capacity_bits(a, part_a, part_b, horizon)
        j_ba = directed_cross_capacity_bits(a, part_b, part_a, horizon)
        values.append(min(j_ab / len(part_a), j_ba / len(part_b)))
    return min(values)


def balanced_observability_cohesion_text(a: np.ndarray, horizon: int) -> float:
    """The v0.2 text definition: J(A->B)/J(A->S), at the same GF(2) intervention law."""
    n = a.shape[0]
    all_nodes = list(range(n))
    values = []
    for part_a in balanced_bipartitions(n):
        set_a = set(part_a)
        part_b = [i for i in range(n) if i not in set_a]
        j_ab = directed_cross_capacity_bits(a, part_a, part_b, horizon)
        j_ba = directed_cross_capacity_bits(a, part_b, part_a, horizon)
        j_as = directed_cross_capacity_bits(a, part_a, all_nodes, horizon)
        j_bs = directed_cross_capacity_bits(a, part_b, all_nodes, horizon)
        r_ab = 0.0 if j_as == 0 else j_ab / j_as
        r_ba = 0.0 if j_bs == 0 else j_ba / j_bs
        values.append(min(r_ab, r_ba))
    return min(values)


def main() -> None:
    n = 8
    systems = {
        "identity": identity(n),
        "cyclic_shift": cyclic_shift(n),
        "invertible_lfsr": invertible_lfsr(n),
        "zero_fill_shift": zero_fill_shift(n),
        "half_memory_half_reset": half_memory_half_reset(n),
        "dense_singular_recurrent": dense_singular_recurrent_8(),
        "dense_gradual_contraction": dense_gradual_contraction_8(),
    }

    horizons = range(1, 2 * n + 1)
    print("n=8 exact GF(2) red-team")
    print("M(T)=rank(A^T), Lambda(T)=n-rank(A^T), G=balanced observability score")
    print()
    for name, a in systems.items():
        ranks = [gf2_rank(gf2_power(a, t)) for t in horizons]
        lambdas = [n - rank for rank in ranks]
        g_code = [balanced_observability_cohesion_code(a, t) for t in (1, 2, 4, 8)]
        g_text = [balanced_observability_cohesion_text(a, t) for t in (1, 2, 4, 8)]
        print(name)
        print("  M(1..16):      ", ranks)
        print("  Lambda(1..16): ", lambdas)
        print("  G_code(T=1,2,4,8): ", [round(value, 3) for value in g_code])
        print("  G_text(T=1,2,4,8): ", [round(value, 3) for value in g_text])
        print()

    # Exact regression checks for the key claims.
    z = zero_fill_shift(n)
    assert [gf2_rank(gf2_power(z, t)) for t in range(1, n + 1)] == list(range(n - 1, -1, -1))
    assert [n - gf2_rank(gf2_power(z, t)) for t in range(1, n + 1)] == list(range(1, n + 1))

    dense = dense_singular_recurrent_8()
    assert is_strongly_connected(dense)
    assert all(gf2_rank(gf2_power(dense, t)) == 7 for t in horizons)
    assert balanced_observability_cohesion_code(dense, 4) == 0.75
    assert balanced_observability_cohesion_text(dense, 4) == 1.0

    gradual = dense_gradual_contraction_8()
    assert is_strongly_connected(gradual)
    assert [gf2_rank(gf2_power(gradual, t)) for t in range(1, 9)] == [7, 6, 5, 4, 4, 4, 4, 4]
    assert balanced_observability_cohesion_code(gradual, 4) == 0.5
    assert balanced_observability_cohesion_text(gradual, 4) == 2.0 / 3.0

    print("All exact regression checks passed.")


if __name__ == "__main__":
    main()
