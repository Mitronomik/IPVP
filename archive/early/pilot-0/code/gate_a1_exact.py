from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, Dict, Mapping, Tuple

from gate_f2_exact import (
    T,
    T_INV,
    inverse_transform_q,
    transform_z,
    transformed_i1_kernel,
)
from gate_i1_exact import I_INDEX, Z_STATES, i1_kernel

Z3 = Tuple[int, int, int]
StateMap = Callable[[Z3], Z3]


def hard_overwrite_z(i: int, b: int, z: Z3) -> Z3:
    out = list(z)
    out[i] = b
    return tuple(out)  # type: ignore[return-value]


def hard_overwrite_q(i: int, b: int, q: Z3) -> Z3:
    out = list(q)
    out[i] = b
    return tuple(out)  # type: ignore[return-value]


def transported_physical_intervention(i: int, b: int, q: Z3) -> Z3:
    """Same physical single-z-latch overwrite represented in q coordinates."""
    z = inverse_transform_q(q)
    return transform_z(hard_overwrite_z(i, b, z))


def map_signature(fn: StateMap) -> Tuple[Z3, ...]:
    return tuple(fn(s) for s in Z_STATES)


def physical_family_in_z() -> Dict[Tuple[int, int], Tuple[Z3, ...]]:
    return {
        (i, b): map_signature(lambda z, i=i, b=b: hard_overwrite_z(i, b, z))
        for i in range(3)
        for b in (0, 1)
    }


def transported_physical_family_in_q() -> Dict[Tuple[int, int], Tuple[Z3, ...]]:
    return {
        (i, b): map_signature(lambda q, i=i, b=b: transported_physical_intervention(i, b, q))
        for i in range(3)
        for b in (0, 1)
    }


def coordinate_harddo_family_in_q() -> Dict[Tuple[int, int], Tuple[Z3, ...]]:
    return {
        (i, b): map_signature(lambda q, i=i, b=b: hard_overwrite_q(i, b, q))
        for i in range(3)
        for b in (0, 1)
    }


def intervention_conjugacy_exact() -> bool:
    for i in range(3):
        for b in (0, 1):
            for z in Z_STATES:
                lhs = transform_z(hard_overwrite_z(i, b, z))
                rhs = transported_physical_intervention(i, b, transform_z(z))
                if lhs != rhs:
                    return False
    return True


def post_intervention_closed_loop_rows_conjugate_exact() -> bool:
    """Intervene before the native step, then compare exact 72-state kernel rows.

    This checks that merely expressing the *same physical intervention* in q coordinates
    does not alter the post-intervention closed-loop experiment.
    """
    kz = i1_kernel("recurrent")
    kq = transformed_i1_kernel()

    for i in range(3):
        for b in (0, 1):
            for z in Z_STATES:
                q = transform_z(z)
                z_do = hard_overwrite_z(i, b, z)
                q_do = transported_physical_intervention(i, b, q)
                if q_do != transform_z(z_do):
                    return False
                for e in range(9):
                    iz = I_INDEX[(z_do, e)]
                    iq = I_INDEX[(q_do, e)]
                    for z2 in Z_STATES:
                        q2 = transform_z(z2)
                        for e2 in range(9):
                            jz = I_INDEX[(z2, e2)]
                            jq = I_INDEX[(q2, e2)]
                            if kz[iz][jz] != kq[iq][jq]:
                                return False
    return True


def explicit_transported_formulas() -> Mapping[str, str]:
    # q=(q0,q1,q2), with z0=q1, z1=q2, z2=q0 xor q1 xor q2.
    # These are exact algebraic forms of a physical z-latch overwrite in q coordinates.
    return {
        "do_z0=b": "q'=(q0 xor q1 xor b, b, q2)",
        "do_z1=b": "q'=(q0 xor q2 xor b, q1, b)",
        "do_z2=b": "q'=(q1 xor q2 xor b, q1, q2)",
    }


def coordinate_q0_witness() -> Mapping[str, object]:
    """Witness that coordinate do(q0=0) is not any physical single-latch overwrite."""
    coord_sig = map_signature(lambda q: hard_overwrite_q(0, 0, q))
    transported = transported_physical_family_in_q()
    return {
        "coordinate_intervention": "do(q0=0) holding q1,q2 fixed",
        "matches_any_transported_single_z_latch_overwrite": any(coord_sig == s for s in transported.values()),
        "physical_z_form": "z2 := z0 xor z1 (state-dependent), z0,z1 unchanged",
    }


@dataclass(frozen=True)
class GateA1Result:
    status: str
    checks: Mapping[str, object]


@lru_cache(maxsize=1)
def run_gate_a1() -> GateA1Result:
    phys_z = physical_family_in_z()
    phys_q = transported_physical_family_in_q()
    coord_q = coordinate_harddo_family_in_q()

    conjugacy = intervention_conjugacy_exact()
    closed_loop = post_intervention_closed_loop_rows_conjugate_exact()

    physical_family_has_6_unique_maps = len(set(phys_z.values())) == 6 and len(set(phys_q.values())) == 6
    coordinate_family_has_6_unique_maps = len(set(coord_q.values())) == 6
    families_equal = set(phys_q.values()) == set(coord_q.values())
    overlap = set(phys_q.values()) & set(coord_q.values())
    zero_overlap = len(overlap) == 0
    q0_witness = coordinate_q0_witness()

    passed = bool(
        conjugacy
        and closed_loop
        and physical_family_has_6_unique_maps
        and coordinate_family_has_6_unique_maps
        and not families_equal
        and zero_overlap
        and not q0_witness["matches_any_transported_single_z_latch_overwrite"]
    )

    return GateA1Result(
        status="PASS_CONDITIONAL_ON_PHYSICAL_INTERVENTION_ANCHOR" if passed else "FAIL",
        checks={
            "same_physics_under_coordinate_relabeling": {
                "single_latch_intervention_conjugacy_exact": conjugacy,
                "post_intervention_full_closed_loop_rows_conjugate_exact": closed_loop,
            },
            "intervention_family_identifiability": {
                "physical_single_z_latch_family_size": len(set(phys_z.values())),
                "transported_physical_family_in_q_size": len(set(phys_q.values())),
                "coordinate_q_harddo_family_size": len(set(coord_q.values())),
                "transported_physical_family_equals_coordinate_q_family": families_equal,
                "family_overlap_count": len(overlap),
                "zero_overlap_exact": zero_overlap,
                "transported_physical_forms": explicit_transported_formulas(),
                "q0_coordinate_witness": q0_witness,
            },
            "interpretation": {
                "F2_basis_attack_is_blocked_if_Xi_phys_is_fixed_to_actual_latches": passed,
                "q_coordinates_are_not_new_physical_components_under_same_Xi_phys": passed,
                "does_not_solve_anchor_problem": True,
                "anchor_remains": "choice/derivation of physical components and admissible local interventions Xi_diag",
                "does_not_make_recurrence_coordinate_invariant_without_anchor": True,
                "new_scalar_added": False,
                "novelty_claim": "none; intervention-based causal identifiability is prior art",
            },
        },
    )


if __name__ == "__main__":
    r = run_gate_a1()
    print("Gate A1:", r.status)
    p = r.checks["intervention_family_identifiability"]
    print("  physical family size:", p["physical_single_z_latch_family_size"])
    print("  q-coordinate family size:", p["coordinate_q_harddo_family_size"])
    print("  family overlap:", p["family_overlap_count"])
    print("  same physical post-intervention dynamics under T:", r.checks["same_physics_under_coordinate_relabeling"]["post_intervention_full_closed_loop_rows_conjugate_exact"])
    print("  conclusion: F2 is an Anchor/intervention-semantics failure, not a contradiction of fixed physical hardware")
