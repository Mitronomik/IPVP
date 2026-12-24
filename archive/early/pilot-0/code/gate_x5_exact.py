from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from typing import Dict, Mapping, Tuple

from gate_r2x1_exact import history_shift_joint
from gate_x4_exact import (
    minimal_predictive_support_family,
    support_recurrence_profile,
)

Q = F
Joint = Mapping[Tuple[Tuple[int, ...], int, int], Q]


@dataclass(frozen=True)
class GateX5Result:
    status: str
    checks: Mapping[str, object]


def redundant_copy_joint() -> Dict[Tuple[Tuple[int, int, int, int], int, int], Q]:
    """Duplicate each component of the frozen two-bit predictive history state.

    Frozen ordering:
      R1,R2 = first physical copy
      P1,P2 = second physical copy

    At the evaluation slice both copies carry exactly the same state:
      (R1,R2,P1,P2)=(Y1,Y0,Y1,Y0).

    This creates exact deterministic information equivalence and therefore
    multiple inclusion-minimal predictive supports. No noise/tolerance is used.
    """
    out: Dict[Tuple[Tuple[int, int, int, int], int, int], Q] = {}
    for ((h1, h2), c, f), p in history_shift_joint().items():
        z = (h1, h2, h1, h2)
        k = (z, c, f)
        out[k] = out.get(k, F(0)) + p
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("redundant-copy joint not normalized")
    return out


def deterministic_kernel(step_fn):
    def kernel(state: Tuple[int, ...]):
        return {tuple(step_fn(tuple(state))): F(1)}
    return kernel


def hybrid_redundant_step(s: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """One recurrent copy + one passive copy under frozen probe drive.

    R=(R1,R2) swaps reciprocally.
    P=(P1,P2) is a one-way shift with fixed new input 0.
    There are no cross-copy causal edges.
    """
    r1, r2, p1, p2 = s
    return (r2, r1, 0, p1)


def double_recurrent_step(s: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Two independently recurrent predictive copies; no cross-copy edges."""
    r1, r2, p1, p2 = s
    return (r2, r1, p2, p1)


def passive_duplicate_step(s: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    """Two independently passive one-way copies; negative recurrence control."""
    r1, r2, p1, p2 = s
    return (0, r1, 0, p1)


def recurrence_map(profile):
    return {
        tuple(row["support"]): bool(row["strongly_connected_internal_dependency_graph"])
        for row in profile
    }


def edge_map(profile):
    return {
        tuple(row["support"]): tuple(row["direct_internal_dependency_edges"])
        for row in profile
    }


def analyze_variant(name: str, step_fn) -> Mapping[str, object]:
    joint = redundant_copy_joint()
    supports = minimal_predictive_support_family(joint, 4)
    pred = supports["predictive_supports"]
    rec = support_recurrence_profile(4, deterministic_kernel(step_fn), pred)
    rmap = recurrence_map(rec)
    return {
        "name": name,
        "predictive_support_family": supports,
        "support_internal_dependency_profiles": rec,
        "support_recurrence_map": rmap,
        "any_support_recurrent": any(rmap.values()) if rmap else False,
        "all_supports_recurrent": bool(rmap) and all(rmap.values()),
        "n_recurrent_supports": sum(int(v) for v in rmap.values()),
    }


def run_gate_x5() -> GateX5Result:
    joint = redundant_copy_joint()
    fam = minimal_predictive_support_family(joint, 4)

    # Deterministic duplicate structure yields every choice of one representative
    # of Y1 and one representative of Y0 as an inclusion-minimal support.
    expected_supports = ((0, 1), (0, 3), (1, 2), (2, 3))

    passive = analyze_variant("two_passive_redundant_copies", passive_duplicate_step)
    hybrid = analyze_variant("one_recurrent_one_passive_redundant_copy", hybrid_redundant_step)
    double = analyze_variant("two_recurrent_redundant_copies", double_recurrent_step)

    expected_hybrid_map = {
        (0, 1): True,
        (0, 3): False,
        (1, 2): False,
        (2, 3): False,
    }
    expected_double_map = {
        (0, 1): True,
        (0, 3): False,
        (1, 2): False,
        (2, 3): True,
    }
    expected_passive_map = {q: False for q in expected_supports}

    support_family_exact = fam["predictive_supports"] == expected_supports
    hybrid_exact = hybrid["support_recurrence_map"] == expected_hybrid_map
    double_exact = double["support_recurrence_map"] == expected_double_map
    passive_exact = passive["support_recurrence_map"] == expected_passive_map

    # X5 exposure 1: a legal choice of equivalent Markov boundary changes the
    # recurrence verdict in the hybrid system.
    selection_dependence_hybrid = (
        hybrid["support_recurrence_map"][(0, 1)]
        and not hybrid["support_recurrence_map"][(2, 3)]
    )

    # X5 exposure 2: even when both predeclared physical copy-modules are
    # recurrent, deterministic componentwise redundancy generates mixed minimal
    # supports which are not recurrent. Thus ALL-supports is not representation
    # neutral either.
    natural_copy_modules_recurrent_in_double = (
        double["support_recurrence_map"][(0, 1)]
        and double["support_recurrence_map"][(2, 3)]
    )
    mixed_supports_nonrecurrent_in_double = (
        not double["support_recurrence_map"][(0, 3)]
        and not double["support_recurrence_map"][(1, 2)]
    )
    all_rule_rejects_double = not double["all_supports_recurrent"]

    # ANY cannot distinguish a single recurrent copy from two recurrent copies;
    # this is recorded as non-identification, not called a false positive.
    any_rule_same_hybrid_and_double = (
        hybrid["any_support_recurrent"]
        and double["any_support_recurrent"]
    )

    exposed = all([
        support_family_exact,
        hybrid_exact,
        double_exact,
        passive_exact,
        selection_dependence_hybrid,
        natural_copy_modules_recurrent_in_double,
        mixed_supports_nonrecurrent_in_double,
        all_rule_rejects_double,
        any_rule_same_hybrid_and_double,
    ])

    checks: Dict[str, object] = {
        "definition": {
            "primary_object": "full inclusion-minimal predictive-support family from X4",
            "new_scalar": False,
            "selection_rule": "none; no support may be chosen post hoc",
            "prior_art_status": (
                "Multiple Markov boundaries under deterministic/information-equivalent "
                "variables are established prior art; X5 is an adversarial application."
            ),
        },
        "component_order": ("R1", "R2", "P1", "P2"),
        "current_redundancy_constraint": "R1=P1=Y1 and R2=P2=Y0 exactly",
        "expected_predictive_supports": expected_supports,
        "observed_predictive_supports": fam["predictive_supports"],
        "support_family_matches_exact": support_family_exact,
        "two_passive_redundant_copies": passive,
        "one_recurrent_one_passive_redundant_copy": hybrid,
        "two_recurrent_redundant_copies": double,
        "selection_dependence_hybrid_exact": selection_dependence_hybrid,
        "double_natural_copy_modules_both_recurrent_exact": natural_copy_modules_recurrent_in_double,
        "double_mixed_minimal_supports_nonrecurrent_exact": mixed_supports_nonrecurrent_in_double,
        "ALL_support_rule_rejects_two_recurrent_copy_system": all_rule_rejects_double,
        "ANY_support_rule_same_for_hybrid_and_double": any_rule_same_hybrid_and_double,
        "interpretation": (
            "X4 correctly preserves the full minimal predictive-support family, but X5 "
            "shows that non-unique information-equivalent supports make a support-level "
            "recurrence verdict selection-dependent. Choosing the recurrent support in "
            "the hybrid system is post-hoc selection. Requiring every minimal support to "
            "be recurrent is also not representation-neutral: with two independently "
            "recurrent redundant copies, mixed information-equivalent supports remain "
            "non-recurrent. Therefore neither ANY nor ALL is preregistered as a subject "
            "criterion. The full family/profile must be retained and interpretation must "
            "return to physically grounded factorization/equivalence structure."
        ),
    }
    return GateX5Result(status="EXPOSED" if exposed else "FAIL", checks=checks)


if __name__ == "__main__":
    r = run_gate_x5()
    print("Gate X5:", r.status)
    print("  supports:", r.checks["observed_predictive_supports"])
    for key in (
        "two_passive_redundant_copies",
        "one_recurrent_one_passive_redundant_copy",
        "two_recurrent_redundant_copies",
    ):
        s = r.checks[key]
        print(
            f"  {key:42s} any={int(s['any_support_recurrent'])} "
            f"all={int(s['all_supports_recurrent'])} map={s['support_recurrence_map']}"
        )
