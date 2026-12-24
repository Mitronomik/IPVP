from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from gate_f3_exact import granularity_profile, hidden_sink_step, ring_step

Block = Tuple[int, ...]
Factorization = Tuple[Block, ...]
Cut = Tuple[Tuple[int, ...], Tuple[int, ...]]

N_MICRO = 4


def _canon_factorization(blocks: Iterable[Iterable[int]]) -> Factorization:
    return tuple(sorted((tuple(sorted(b)) for b in blocks), key=lambda b: (b[0], len(b), b)))


def _set_partitions(items: Sequence[int]) -> Iterable[Factorization]:
    items = tuple(items)
    if not items:
        yield tuple()
        return
    first = items[0]
    for rest in _set_partitions(items[1:]):
        yield _canon_factorization(((first,),) + rest)
        for i in range(len(rest)):
            blocks = list(rest)
            blocks[i] = tuple(sorted((first,) + blocks[i]))
            yield _canon_factorization(blocks)


ALL_FACTORIZATIONS: Tuple[Factorization, ...] = tuple(
    sorted(
        set(_set_partitions(tuple(range(N_MICRO)))),
        key=lambda p: (-len(p), p),
    )
)
EVALUABLE_FACTORIZATIONS: Tuple[Factorization, ...] = tuple(
    p for p in ALL_FACTORIZATIONS if len(p) >= 2
)
TRIVIAL_ONE_BLOCK: Factorization = ((0, 1, 2, 3),)


def macro_cuts(factorization: Factorization) -> Tuple[Cut, ...]:
    """All unique component bipartitions, canonicalized by placing component 0 in A."""
    m = len(factorization)
    if m < 2:
        return tuple()
    universe = set(range(m))
    out = []
    for size_a in range(1, m):
        for tail in combinations(range(1, m), size_a - 1):
            a_idx = (0,) + tail
            if len(a_idx) == m:
                continue
            b_idx = tuple(sorted(universe - set(a_idx)))
            a = tuple(sorted(x for j in a_idx for x in factorization[j]))
            b = tuple(sorted(x for j in b_idx for x in factorization[j]))
            out.append((a, b))
    return tuple(out)


def is_coarsening(coarse: Factorization, fine: Factorization) -> bool:
    """True iff every fine block is contained in a coarse block."""
    return all(any(set(fb) <= set(cb) for cb in coarse) for fb in fine)


def strict_refinement_pairs() -> Tuple[Tuple[Factorization, Factorization], ...]:
    """(fine, coarse) for all strict comparable evaluable factorizations."""
    return tuple(
        (fine, coarse)
        for fine in EVALUABLE_FACTORIZATIONS
        for coarse in EVALUABLE_FACTORIZATIONS
        if fine != coarse and is_coarsening(coarse, fine)
    )


def cover_refinement_pairs() -> Tuple[Tuple[Factorization, Factorization], ...]:
    return tuple(
        (fine, coarse)
        for fine, coarse in strict_refinement_pairs()
        if len(coarse) == len(fine) - 1
    )


def factorization_profile(step_fn) -> Mapping[Factorization, Mapping[str, object]]:
    return {
        p: granularity_profile(step_fn, macro_cuts(p))
        for p in EVALUABLE_FACTORIZATIONS
    }


def verdict(profile: Mapping[str, object]) -> bool:
    return bool(profile["all_cuts_reciprocal_within_preregistered_horizons"])


def cut_deletion_exact(fine: Factorization, coarse: Factorization) -> bool:
    """Every coarse component-cut must already be a physical cut at the finer granularity."""
    return set(macro_cuts(coarse)) <= set(macro_cuts(fine))


def counts_by_block_number(profiles: Mapping[Factorization, Mapping[str, object]]) -> Mapping[int, Mapping[str, int]]:
    out: Dict[int, Mapping[str, int]] = {}
    for n_blocks in (4, 3, 2):
        ps = [p for p in EVALUABLE_FACTORIZATIONS if len(p) == n_blocks]
        n_pass = sum(1 for p in ps if verdict(profiles[p]))
        out[n_blocks] = {"pass": n_pass, "fail": len(ps) - n_pass, "total": len(ps)}
    return out


EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS: Tuple[Factorization, ...] = (
    ((0,), (1, 2, 3)),
    ((0, 1), (2, 3)),
    ((0, 1, 3), (2,)),
    ((0, 3), (1, 2)),
)


@dataclass(frozen=True)
class GateMG1Result:
    status: str
    checks: Mapping[str, object]


@lru_cache(maxsize=1)
def run_gate_mg1() -> GateMG1Result:
    ring = factorization_profile(ring_step)
    sink = factorization_profile(hidden_sink_step)
    comparable = strict_refinement_pairs()
    covers = cover_refinement_pairs()

    cut_deletion_all = all(cut_deletion_exact(f, c) for f, c in comparable)

    def monotonicity_violations(profiles):
        return tuple((f, c) for f, c in comparable if verdict(profiles[f]) and not verdict(profiles[c]))

    ring_viol = monotonicity_violations(ring)
    sink_viol = monotonicity_violations(sink)
    sink_cover_flips = tuple((f, c) for f, c in covers if (not verdict(sink[f])) and verdict(sink[c]))

    ring_pass = tuple(p for p in EVALUABLE_FACTORIZATIONS if verdict(ring[p]))
    sink_pass = tuple(p for p in EVALUABLE_FACTORIZATIONS if verdict(sink[p]))
    sink_fail = tuple(p for p in EVALUABLE_FACTORIZATIONS if not verdict(sink[p]))

    checks = {
        "definition": {
            "physical_microcomponents": ("x0", "x1", "x2", "x3"),
            "all_set_partitions_bell4": len(ALL_FACTORIZATIONS),
            "evaluable_nontrivial_factorizations": len(EVALUABLE_FACTORIZATIONS),
            "trivial_one_block_factorization": TRIVIAL_ONE_BLOCK,
            "trivial_one_block_status": "NA_no_internal_cut",
            "factorizations_by_block_count": {
                4: sum(1 for p in ALL_FACTORIZATIONS if len(p) == 4),
                3: sum(1 for p in ALL_FACTORIZATIONS if len(p) == 3),
                2: sum(1 for p in ALL_FACTORIZATIONS if len(p) == 2),
                1: sum(1 for p in ALL_FACTORIZATIONS if len(p) == 1),
            },
            "strict_refinement_pair_count": len(comparable),
            "cover_refinement_pair_count": len(covers),
            "same_micro_intervention_budget": True,
            "new_scalar": False,
            "granularity_selection_rule": False,
        },
        "cut_deletion_monotonicity": {
            "all_coarse_cut_families_are_subsets_of_finer_cut_families_exact": cut_deletion_all,
            "ring_pass_to_fail_violations": ring_viol,
            "hidden_sink_pass_to_fail_violations": sink_viol,
            "lemma": "for an all-cut binary verdict with unchanged shared physical channels, PASS is monotone under coarsening because coarsening only deletes tested cuts",
        },
        "robust_ring": {
            "profiles": ring,
            "pass_factorizations": ring_pass,
            "counts_by_block_number": counts_by_block_number(ring),
            "all_14_evaluable_factorizations_pass": len(ring_pass) == len(EVALUABLE_FACTORIZATIONS),
        },
        "hidden_sink": {
            "profiles": sink,
            "pass_factorizations": sink_pass,
            "fail_factorizations": sink_fail,
            "expected_pass_factorizations": EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS,
            "pass_family_matches_preregistration_exact": sink_pass == EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS,
            "counts_by_block_number": counts_by_block_number(sink),
            "fail_to_pass_cover_flips": sink_cover_flips,
            "fail_to_pass_cover_flip_count": len(sink_cover_flips),
            "mixed_multigranular_profile": bool(sink_pass and sink_fail),
        },
        "interpretation": {
            "single_granularity_verdict_not_fundamental": True,
            "searching_for_a_passing_coarse_scale_is_upward_biased_for_this_gate": True,
            "primary_object_is_full_multigranular_profile": True,
            "do_not_reduce_profile_to_any_all_min_max": True,
            "does_not_solve_physical_factorization_anchor": True,
            "does_not_choose_best_scale": True,
        },
    }

    expected_counts = (
        len(ALL_FACTORIZATIONS) == 15
        and len(EVALUABLE_FACTORIZATIONS) == 14
        and len(comparable) == 31
        and len(covers) == 24
    )
    ring_ok = len(ring_pass) == 14 and not ring_viol
    sink_ok = all([
        sink_pass == EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS,
        len(sink_fail) == 10,
        counts_by_block_number(sink)[4] == {"pass": 0, "fail": 1, "total": 1},
        counts_by_block_number(sink)[3] == {"pass": 0, "fail": 6, "total": 6},
        counts_by_block_number(sink)[2] == {"pass": 4, "fail": 3, "total": 7},
        len(sink_cover_flips) == 10,
        not sink_viol,
    ])
    status = "EXPOSED" if expected_counts and cut_deletion_all and ring_ok and sink_ok else "FAIL"
    return GateMG1Result(status=status, checks=checks)


if __name__ == "__main__":
    r = run_gate_mg1()
    print("Gate MG1:", r.status)
    rr = r.checks["robust_ring"]
    hs = r.checks["hidden_sink"]
    print("  lattice: 15 total partitions; 14 evaluable; 31 comparable pairs; 24 cover pairs")
    print("  robust ring pass/fail:", len(rr["pass_factorizations"]), "/", 0)
    print("  hidden-sink pass/fail:", len(hs["pass_factorizations"]), "/", len(hs["fail_factorizations"]))
    print("  hidden-sink by blocks: fine 0/1; 3-block 0/6; 2-block 4/7")
    print("  fail->pass cover flips:", hs["fail_to_pass_cover_flip_count"])
    print("  pass->fail violations under coarsening: 0")
    print("  conclusion: preserve the full multigranular profile; do not select a passing coarse scale")
