from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from math import log2
from typing import Dict, Mapping, Sequence, Tuple

from gate_x4_exact import (
    deterministic_kernel,
    minimal_predictive_support_family,
    support_recurrence_profile,
)

Q = F
Joint = Mapping[Tuple[Tuple[int, ...], int, int], Q]


@dataclass(frozen=True)
class GateX6Result:
    status: str
    checks: Mapping[str, object]


def xor_synergy_joint() -> Dict[Tuple[Tuple[int, int, int], int, int], Q]:
    """Exact XOR predictive joint with one irrelevant physical bit.

    Frozen component ordering:
      Z=(X1,X2,N)
      C=0 (trivial frozen current-interface condition)
      F=X1 xor X2

    X1,X2,N are independent fair bits. Hence neither X1 nor X2 alone is
    predictive of F, while the pair (X1,X2) determines F exactly. N is a
    strictly irrelevant physical appendage.
    """
    out: Dict[Tuple[Tuple[int, int, int], int, int], Q] = {}
    for x1 in (0, 1):
        for x2 in (0, 1):
            for n in (0, 1):
                z = (x1, x2, n)
                f = x1 ^ x2
                out[(z, 0, f)] = F(1, 8)
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("XOR joint not normalized")
    return out


def project_joint(joint: Joint, subset: Sequence[int]) -> Dict[Tuple[Tuple[int, ...], int, int], Q]:
    out: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}
    q = tuple(subset)
    for (z, c, f), p in joint.items():
        zp = tuple(z[i] for i in q)
        k = (zp, c, f)
        out[k] = out.get(k, F(0)) + p
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("projected joint not normalized")
    return out


def exact_conditional_independence_projected(joint: Joint) -> bool:
    """Exact test Z ⟂ F | C for a projected joint."""
    p_c: Dict[int, Q] = {}
    p_zc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    for (z, c, f), p in joint.items():
        p_c[c] = p_c.get(c, F(0)) + p
        p_zc[(z, c)] = p_zc.get((z, c), F(0)) + p
        p_fc[(f, c)] = p_fc.get((f, c), F(0)) + p
    zs = tuple(sorted({z for z, _, _ in joint}, key=repr))
    cs = tuple(sorted({c for _, c, _ in joint}))
    fs = tuple(sorted({f for _, _, f in joint}))
    for z in zs:
        for c in cs:
            for f in fs:
                lhs = joint.get((z, c, f), F(0)) * p_c.get(c, F(0))
                rhs = p_zc.get((z, c), F(0)) * p_fc.get((f, c), F(0))
                if lhs != rhs:
                    return False
    return True


def conditional_mutual_information_bits(joint: Joint) -> float:
    p_c: Dict[int, Q] = {}
    p_zc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    for (z, c, f), p in joint.items():
        p_c[c] = p_c.get(c, F(0)) + p
        p_zc[(z, c)] = p_zc.get((z, c), F(0)) + p
        p_fc[(f, c)] = p_fc.get((f, c), F(0)) + p
    total = 0.0
    for (z, c, f), p in joint.items():
        if p == 0:
            continue
        ratio = (p * p_c[c]) / (p_zc[(z, c)] * p_fc[(f, c)])
        total += float(p) * log2(float(ratio))
    return total


def passive_xor_step(s: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """One-way physical dynamics on the synergistic support; N is inert."""
    x1, x2, n = s
    return (0, x1, n)


def recurrent_xor_step(s: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Reciprocal physical dynamics on the same synergistic support; N inert."""
    x1, x2, n = s
    return (x2, x1, n)


def recurrence_for(step_fn, supports):
    return support_recurrence_profile(3, deterministic_kernel(step_fn), supports)


def run_gate_x6() -> GateX6Result:
    joint = xor_synergy_joint()
    fam = minimal_predictive_support_family(joint, 3)
    supports = fam["predictive_supports"]

    j_x1 = conditional_mutual_information_bits(project_joint(joint, (0,)))
    j_x2 = conditional_mutual_information_bits(project_joint(joint, (1,)))
    j_n = conditional_mutual_information_bits(project_joint(joint, (2,)))
    j_pair = conditional_mutual_information_bits(project_joint(joint, (0, 1)))

    x1_indep = exact_conditional_independence_projected(project_joint(joint, (0,)))
    x2_indep = exact_conditional_independence_projected(project_joint(joint, (1,)))
    n_indep = exact_conditional_independence_projected(project_joint(joint, (2,)))
    pair_nonindep = not exact_conditional_independence_projected(project_joint(joint, (0, 1)))

    expected_supports = ((0, 1),)
    support_exact = supports == expected_supports

    passive_rec = recurrence_for(passive_xor_step, supports)
    recurrent_rec = recurrence_for(recurrent_xor_step, supports)

    passive_edges = passive_rec[0]["direct_internal_dependency_edges"] if passive_rec else tuple()
    recurrent_edges = recurrent_rec[0]["direct_internal_dependency_edges"] if recurrent_rec else tuple()
    passive_sc = passive_rec[0]["strongly_connected_internal_dependency_graph"] if passive_rec else False
    recurrent_sc = recurrent_rec[0]["strongly_connected_internal_dependency_graph"] if recurrent_rec else False

    # The deliberately-invalid marginal-relevance selector would discard every
    # physical bit, even though the exact minimal predictive support is {0,1}.
    marginally_relevant_bits = tuple(
        i for i, indep in enumerate((x1_indep, x2_indep, n_indep)) if not indep
    )
    naive_marginal_filter_fails = marginally_relevant_bits == tuple() and support_exact

    # The pair determines a fair target exactly: I((X1,X2);F|C)=1 bit.
    exact_xor_information_pattern = (
        x1_indep and x2_indep and n_indep and pair_nonindep
        and abs(j_x1) < 1e-15
        and abs(j_x2) < 1e-15
        and abs(j_n) < 1e-15
        and abs(j_pair - 1.0) < 1e-15
    )

    recurrence_pattern_exact = (
        passive_edges == ((0, 1),)
        and not passive_sc
        and recurrent_edges == ((0, 1), (1, 0))
        and recurrent_sc
    )

    passed = all([
        support_exact,
        exact_xor_information_pattern,
        naive_marginal_filter_fails,
        recurrence_pattern_exact,
    ])

    checks: Dict[str, object] = {
        "definition": {
            "primary_object": "full inclusion-minimal predictive-support family from X4/X5",
            "new_scalar": False,
            "pid_used_as_measure": False,
            "prior_art_status": (
                "XOR joint-only predictive information is the standard pure-synergy "
                "example in partial-information-decomposition literature. X6 only "
                "tests support enumeration and does not claim a new synergy measure."
            ),
        },
        "component_order": ("X1", "X2", "N"),
        "target": "F = X1 XOR X2; C is frozen/trivial; N is independent fair noise",
        "individual_exact_conditional_independence": {
            "X1": x1_indep,
            "X2": x2_indep,
            "N": n_indep,
        },
        "joint_X1_X2_predictively_nontrivial_exact": pair_nonindep,
        "diagnostic_information_bits": {
            "I_X1_F_given_C": j_x1,
            "I_X2_F_given_C": j_x2,
            "I_N_F_given_C": j_n,
            "I_X1_X2_F_given_C": j_pair,
        },
        "expected_predictive_supports": expected_supports,
        "observed_predictive_supports": supports,
        "support_family_matches_exact": support_exact,
        "naive_individual_relevance_selector": marginally_relevant_bits,
        "naive_marginal_filter_fails_exact": naive_marginal_filter_fails,
        "passive_synergistic_support_recurrence_profile": passive_rec,
        "recurrent_synergistic_support_recurrence_profile": recurrent_rec,
        "recurrence_pattern_matches_exact": recurrence_pattern_exact,
        "interpretation": (
            "X6 shows that the X4/X5 minimal-support machinery does not require "
            "marginal predictive relevance of each physical component. A purely "
            "joint/XOR predictive dependency is retained as support {X1,X2}, while "
            "an irrelevant physical bit is excluded. The same synergistic predictive "
            "support can then be paired with one-way or reciprocal internal dynamics. "
            "This is an implementation/structural control only; no PID atom or synergy "
            "score is added to Gamma."
        ),
    }
    return GateX6Result(status="PASS" if passed else "FAIL", checks=checks)


if __name__ == "__main__":
    r = run_gate_x6()
    print("Gate X6:", r.status)
    print("  predictive supports:", r.checks["observed_predictive_supports"])
    info = r.checks["diagnostic_information_bits"]
    print(f"  I(X1;F|C):      {info['I_X1_F_given_C']:.15f} bits")
    print(f"  I(X2;F|C):      {info['I_X2_F_given_C']:.15f} bits")
    print(f"  I((X1,X2);F|C): {info['I_X1_X2_F_given_C']:.15f} bits")
