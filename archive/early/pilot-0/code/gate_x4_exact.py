from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from typing import Dict, Mapping, Sequence, Tuple

from gate_r2x1_exact import (
    exact_conditional_independence,
    history_shift_joint,
    lfsr4_step,
)
from gate_x1_exact import product_predictive_joint
from gate_x2_exact import (
    integrated_predictor_joint_t2,
    lfsr_external_predictive_joint,
    passive_shift_step_y0,
    integrated_predictor_step_y0,
)
from gate_x3_exact import EPS_CONFIRM, weak_bridge_kernel

Q = F
Joint = Mapping[Tuple[Tuple[int, ...], int, int], Q]


@dataclass(frozen=True)
class GateX4Result:
    status: str
    checks: Mapping[str, object]


def _subset_tuple(z: Sequence[int], idx: Sequence[int]) -> Tuple[int, ...]:
    return tuple(z[i] for i in idx)


def exact_future_independent_of_complement_given_subset_current(
    joint: Joint,
    subset: Sequence[int],
    n_bits: int,
) -> bool:
    """Exact CI test F ⟂ Z_complement | Z_subset, C.

    C is the frozen accessible current-interface variable used by the earlier
    controlled-prediction gates.  All equalities are rational cross products;
    no MI threshold is used.
    """
    q = tuple(sorted(subset))
    r = tuple(i for i in range(n_bits) if i not in q)

    p_qc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_rqc: Dict[Tuple[Tuple[int, ...], Tuple[int, ...], int], Q] = {}
    p_fqc: Dict[Tuple[int, Tuple[int, ...], int], Q] = {}
    p_rfqc: Dict[Tuple[Tuple[int, ...], int, Tuple[int, ...], int], Q] = {}

    for (z, c, f), p in joint.items():
        qv = _subset_tuple(z, q)
        rv = _subset_tuple(z, r)
        p_qc[(qv, c)] = p_qc.get((qv, c), F(0)) + p
        p_rqc[(rv, qv, c)] = p_rqc.get((rv, qv, c), F(0)) + p
        p_fqc[(f, qv, c)] = p_fqc.get((f, qv, c), F(0)) + p
        p_rfqc[(rv, f, qv, c)] = p_rfqc.get((rv, f, qv, c), F(0)) + p

    q_values = tuple(sorted({k[0] for k in p_qc}, key=repr))
    r_values = tuple(sorted({k[0] for k in p_rqc}, key=repr)) or (tuple(),)
    c_values = tuple(sorted({k[1] for k in p_qc}))
    f_values = tuple(sorted({k[0] for k in p_fqc}))

    for qv in q_values:
        for c in c_values:
            base = p_qc.get((qv, c), F(0))
            for rv in r_values:
                for f in f_values:
                    lhs = p_rfqc.get((rv, f, qv, c), F(0)) * base
                    rhs = p_rqc.get((rv, qv, c), F(0)) * p_fqc.get((f, qv, c), F(0))
                    if lhs != rhs:
                        return False
    return True


def exact_subset_predictively_nontrivial(
    joint: Joint,
    subset: Sequence[int],
) -> bool:
    """Exact negation of F ⟂ Z_subset | C."""
    q = tuple(sorted(subset))
    if not q:
        return False

    p_c: Dict[int, Q] = {}
    p_qc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    p_qfc: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}

    for (z, c, f), p in joint.items():
        qv = _subset_tuple(z, q)
        p_c[c] = p_c.get(c, F(0)) + p
        p_qc[(qv, c)] = p_qc.get((qv, c), F(0)) + p
        p_fc[(f, c)] = p_fc.get((f, c), F(0)) + p
        p_qfc[(qv, f, c)] = p_qfc.get((qv, f, c), F(0)) + p

    q_values = tuple(sorted({k[0] for k in p_qc}, key=repr))
    c_values = tuple(sorted(p_c))
    f_values = tuple(sorted({k[0] for k in p_fc}))

    for qv in q_values:
        for c in c_values:
            for f in f_values:
                lhs = p_qfc.get((qv, f, c), F(0)) * p_c.get(c, F(0))
                rhs = p_qc.get((qv, c), F(0)) * p_fc.get((f, c), F(0))
                if lhs != rhs:
                    return True
    return False


def minimal_predictive_support_family(joint: Joint, n_bits: int) -> Mapping[str, object]:
    """Enumerate the full inclusion-minimal predictive-sufficiency family.

    A sufficient subset Q satisfies F ⟂ Z_complement | Q,C. Inclusion-minimal
    sufficient subsets are conditional Markov-boundary / minimal predictive
    support objects.  We preserve the entire family rather than choose one.

    A 'predictive support' additionally has nontrivial prediction F !⟂ Q | C.
    Thus a prediction-free control may have the empty set as a minimal
    sufficient subset but has no nontrivial predictive support.
    """
    sufficient = []
    for r in range(n_bits + 1):
        for q in combinations(range(n_bits), r):
            if exact_future_independent_of_complement_given_subset_current(joint, q, n_bits):
                sufficient.append(tuple(q))

    minimal = []
    for q in sufficient:
        sq = set(q)
        if not any(set(other) < sq for other in sufficient):
            minimal.append(q)

    predictive = [q for q in minimal if exact_subset_predictively_nontrivial(joint, q)]
    return {
        "n_bits": n_bits,
        "sufficient_subsets": tuple(sufficient),
        "minimal_sufficient_subsets": tuple(minimal),
        "predictive_supports": tuple(predictive),
        "whole_predictive_nontrivial_exact": not exact_conditional_independence(joint),
    }


def deterministic_kernel(step_fn):
    def kernel(state: Tuple[int, ...]) -> Mapping[Tuple[int, ...], Q]:
        return {tuple(step_fn(tuple(state))): F(1)}
    return kernel


def bit_marginal_next(
    kernel,
    state: Tuple[int, ...],
    target_bit: int,
) -> Tuple[Q, Q]:
    p = [F(0), F(0)]
    for ns, w in kernel(state).items():
        p[ns[target_bit]] += w
    if sum(p, F(0)) != 1:
        raise AssertionError("next-bit marginal is not stochastic")
    return tuple(p)  # type: ignore[return-value]


def direct_causal_dependency_edges(
    n_bits: int,
    kernel,
    support: Sequence[int],
) -> Tuple[Tuple[int, int], ...]:
    """Exact one-step internal causal-dependency graph restricted to support.

    i->j exists iff there is a background assignment for all other physical
    bits for which changing only bit i changes the exact distribution of j'.
    This is a structural dependency diagnostic, not E_probe and not a new
    integration measure.
    """
    q = tuple(sorted(support))
    edges = []
    for i in q:
        for j in q:
            if i == j:
                continue
            found = False
            other = tuple(k for k in range(n_bits) if k != i)
            for bg in product((0, 1), repeat=len(other)):
                s0 = [0] * n_bits
                for k, v in zip(other, bg):
                    s0[k] = v
                s1 = list(s0)
                s0[i] = 0
                s1[i] = 1
                if bit_marginal_next(kernel, tuple(s0), j) != bit_marginal_next(kernel, tuple(s1), j):
                    found = True
                    break
            if found:
                edges.append((i, j))
    return tuple(edges)


def strongly_connected_support(support: Sequence[int], edges: Sequence[Tuple[int, int]]) -> bool:
    q = tuple(sorted(support))
    if len(q) < 2:
        return False
    adj = {i: set() for i in q}
    for a, b in edges:
        if a in adj and b in adj:
            adj[a].add(b)

    def reaches(start: int) -> set[int]:
        seen = {start}
        stack = [start]
        while stack:
            x = stack.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return seen

    return all(reaches(i) == set(q) for i in q)


def support_recurrence_profile(
    n_bits: int,
    kernel,
    supports: Sequence[Sequence[int]],
) -> Tuple[Mapping[str, object], ...]:
    out = []
    for q in supports:
        edges = direct_causal_dependency_edges(n_bits, kernel, q)
        out.append({
            "support": tuple(q),
            "direct_internal_dependency_edges": edges,
            "strongly_connected_internal_dependency_graph": strongly_connected_support(q, edges),
        })
    return tuple(out)


def system_summary(name: str, joint: Joint, n_bits: int, kernel) -> Mapping[str, object]:
    supports = minimal_predictive_support_family(joint, n_bits)
    rec = support_recurrence_profile(n_bits, kernel, supports["predictive_supports"])
    any_support_recurrent = any(x["strongly_connected_internal_dependency_graph"] for x in rec)
    all_supports_recurrent = bool(rec) and all(x["strongly_connected_internal_dependency_graph"] for x in rec)
    return {
        "name": name,
        "predictive_support_family": supports,
        "support_internal_dependency_profiles": rec,
        "any_minimal_predictive_support_strongly_connected": any_support_recurrent,
        "all_minimal_predictive_supports_strongly_connected": all_supports_recurrent,
    }


def run_gate_x4() -> GateX4Result:
    passive = system_summary(
        "passive_shift",
        history_shift_joint(),
        2,
        deterministic_kernel(passive_shift_step_y0),
    )
    lfsr = system_summary(
        "independent_lfsr",
        lfsr_external_predictive_joint(),
        4,
        deterministic_kernel(lfsr4_step),
    )
    weak = system_summary(
        "weak_bridge_frankenstein_eps_1_64",
        product_predictive_joint(),
        6,
        lambda s: weak_bridge_kernel(tuple(s), EPS_CONFIRM),
    )
    integrated = system_summary(
        "integrated_recurrent_predictor",
        integrated_predictor_joint_t2(),
        2,
        deterministic_kernel(integrated_predictor_step_y0),
    )

    # Confirmatory support identities.
    passive_supports = passive["predictive_support_family"]["predictive_supports"]
    weak_supports = weak["predictive_support_family"]["predictive_supports"]
    integrated_supports = integrated["predictive_support_family"]["predictive_supports"]
    lfsr_supports = lfsr["predictive_support_family"]["predictive_supports"]

    weak_edges = weak["support_internal_dependency_profiles"][0]["direct_internal_dependency_edges"]
    integrated_edges = integrated["support_internal_dependency_profiles"][0]["direct_internal_dependency_edges"]

    expected = {
        "passive_shift_supports": ((0, 1),),
        "independent_lfsr_supports": tuple(),
        "weak_bridge_supports": ((0, 1),),
        "integrated_supports": ((0, 1),),
        "passive_support_strongly_connected": False,
        "weak_support_strongly_connected": False,
        "integrated_support_strongly_connected": True,
        "weak_support_edges": ((0, 1),),
        "integrated_support_edges": ((0, 1), (1, 0)),
    }
    observed = {
        "passive_shift_supports": passive_supports,
        "independent_lfsr_supports": lfsr_supports,
        "weak_bridge_supports": weak_supports,
        "integrated_supports": integrated_supports,
        "passive_support_strongly_connected": passive["all_minimal_predictive_supports_strongly_connected"],
        "weak_support_strongly_connected": weak["all_minimal_predictive_supports_strongly_connected"],
        "integrated_support_strongly_connected": integrated["all_minimal_predictive_supports_strongly_connected"],
        "weak_support_edges": weak_edges,
        "integrated_support_edges": integrated_edges,
    }

    # No-threshold family: changing prospective weak-bridge epsilon cannot add
    # LFSR bits to the frozen current predictive Markov boundary; and among the
    # support bits the direct graph remains one-way for all preregistered eps.
    eps_family = (F(0), F(1, 256), F(1, 64), F(1, 16), F(1, 4))
    weak_family = {}
    family_stable = True
    for eps in eps_family:
        rec = support_recurrence_profile(
            6,
            lambda s, e=eps: weak_bridge_kernel(tuple(s), e),
            ((0, 1),),
        )[0]
        weak_family[str(eps)] = rec
        family_stable = family_stable and (
            rec["direct_internal_dependency_edges"] == ((0, 1),)
            and not rec["strongly_connected_internal_dependency_graph"]
        )

    pattern_matches = observed == expected
    passed = all([
        pattern_matches,
        family_stable,
        weak["predictive_support_family"]["whole_predictive_nontrivial_exact"],
        integrated["predictive_support_family"]["whole_predictive_nontrivial_exact"],
        not lfsr["predictive_support_family"]["whole_predictive_nontrivial_exact"],
    ])

    checks: Dict[str, object] = {
        "definition": {
            "minimal_predictive_support": (
                "full inclusion-minimal family Q such that F is exactly conditionally "
                "independent of Z\\Q given Q and current accessible interface C; "
                "nontrivial supports additionally require F not independent of Q given C"
            ),
            "prior_art_status": (
                "This is a conditional Markov-boundary / minimal predictive-sufficiency "
                "construction, not a novelty claim. The full family is retained."
            ),
            "support_internal_graph": (
                "exact one-step causal-dependency graph restricted to the same physical "
                "support; structural diagnostic only, not E_probe and not a consciousness scalar"
            ),
        },
        "passive_shift": passive,
        "independent_lfsr": lfsr,
        "weak_bridge_frankenstein": weak,
        "integrated_recurrent_predictor": integrated,
        "expected_pattern": expected,
        "observed_pattern": observed,
        "pattern_matches_preregistration": pattern_matches,
        "weak_bridge_eps_family_support_internal_graph": weak_family,
        "weak_bridge_support_graph_stable_without_threshold": family_stable,
        "interpretation": (
            "X3 showed that arbitrarily weak reciprocal bridges defeat a binary all-cut "
            "connectivity gate. X4 localizes the controlled predictive content first. In "
            "the weak-bridge Frankenstein system the unique minimal predictive support is "
            "still the two-bit history tape; all LFSR bits are predictively redundant given "
            "that tape and the current interface. The causal dependency graph internal to "
            "that same support is one-way, not strongly connected. The integrated predictor "
            "has the same two-bit minimal predictive support but reciprocal internal direct "
            "dependencies. This rejects the X3 weak-bridge false positive without choosing "
            "an epsilon threshold. It does not solve subject boundaries, does not replace "
            "E_probe/E_cap, and may fail under redundant or non-unique Markov boundaries; "
            "those are mandatory next adversarial controls."
        ),
    }
    return GateX4Result(status="PASS" if passed else "FAIL", checks=checks)


if __name__ == "__main__":
    r = run_gate_x4()
    print("Gate X4:", r.status)
    for key in ("passive_shift", "independent_lfsr", "weak_bridge_frankenstein", "integrated_recurrent_predictor"):
        s = r.checks[key]
        fam = s["predictive_support_family"]["predictive_supports"]
        print(f"  {key:32s} predictive_supports={fam} recurrent_support={int(s['any_minimal_predictive_support_strongly_connected'])}")
