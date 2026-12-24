from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from typing import Dict, Mapping, Sequence, Tuple

from gate_r2x1_exact import (
    cmi_state_future_given_current_bits,
    exact_conditional_independence,
)
from gate_x1_exact import (
    exact_future_independent_of_lfsr_given_history_current,
    product_predictive_joint,
    product_step_fixed_y0,
)
from gate_x2_exact import HORIZONS, all_cut_probe_profile

Q = F
BitState6 = Tuple[int, int, int, int, int, int]
Trajectory1 = Tuple[int, ...]
EPS_CONFIRM = F(1, 64)


@dataclass(frozen=True)
class GateX3Result:
    status: str
    checks: Mapping[str, object]


def unique_bipartitions(n: int):
    vertices = tuple(range(n))
    out = []
    for r in range(1, n):
        for a in combinations(vertices, r):
            if 0 not in a:
                continue
            b = tuple(i for i in vertices if i not in a)
            out.append((tuple(a), b))
    return tuple(out)


def weak_bridge_kernel(state: BitState6, eps: Q = EPS_CONFIRM) -> Mapping[BitState6, Q]:
    """Stochastic prospective internal dynamics for the weak-bridge X3 family.

    State order: (H1,H2,L1,L2,L3,L4). External recurrence-probe drive is Y=0.

    Base X1 product at eps=0:
      H1'=0, H2'=H1
      (L1',L2',L3',L4')=(L2,L3,L4,L1 xor L4)

    Two independent Bernoulli(eps) bridge events are added:
      LFSR -> tape: if active, H1'=L1 instead of 0
      tape -> LFSR: if active, L1'=H2 instead of L2

    Thus eps=0 is exactly the disconnected X1 recurrence dynamics, whereas every
    eps>0 inserts genuine bidirectional causal paths.  No threshold is used.
    """
    if not (F(0) <= eps <= F(1)):
        raise ValueError("eps must lie in [0,1]")
    h1, h2, l1, l2, l3, l4 = state
    out: Dict[BitState6, Q] = defaultdict(F)
    for lfsr_to_tape in (0, 1):
        p_lt = eps if lfsr_to_tape else (1 - eps)
        for tape_to_lfsr in (0, 1):
            p_tl = eps if tape_to_lfsr else (1 - eps)
            nxt: BitState6 = (
                l1 if lfsr_to_tape else 0,
                h1,
                h2 if tape_to_lfsr else l2,
                l3,
                l4,
                l1 ^ l4,
            )
            out[nxt] += p_lt * p_tl
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("weak bridge kernel not exactly stochastic")
    return dict(out)


def _initial_uniform_after_set(bit: int, value: int) -> Mapping[BitState6, Q]:
    out: Dict[BitState6, Q] = defaultdict(F)
    for s in product((0, 1), repeat=6):
        a = list(s)
        a[bit] = value
        out[tuple(a)] += F(1, 64)
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("intervened initial ensemble not normalized")
    return dict(out)


def single_target_trajectory_row(
    source_bit: int,
    source_value: int,
    target_bit: int,
    horizon: int,
    eps: Q = EPS_CONFIRM,
) -> Mapping[Trajectory1, Q]:
    """Exact row for set(source_bit=value) -> target-bit trajectory.

    A difference between the value-0 and value-1 rows is an exact witness that
    the full allowed finite probe channel has positive capacity.  We never
    infer magnitude from a threshold: for a finite DMC capacity is zero iff all
    input rows are identical.
    """
    dist: Dict[Tuple[BitState6, Trajectory1], Q] = {
        (s, tuple()): p for s, p in _initial_uniform_after_set(source_bit, source_value).items()
    }
    for _ in range(horizon):
        nxt_dist: Dict[Tuple[BitState6, Trajectory1], Q] = defaultdict(F)
        for (s, tr), p in dist.items():
            for ns, q in weak_bridge_kernel(s, eps).items():
                nxt_dist[(ns, tr + (ns[target_bit],))] += p * q
        dist = dict(nxt_dist)

    out: Dict[Trajectory1, Q] = defaultdict(F)
    for (_s, tr), p in dist.items():
        out[tr] += p
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("trajectory row not normalized")
    return dict(out)


def pair_influence_positive_exact(
    source_bit: int,
    target_bit: int,
    horizon: int,
    eps: Q = EPS_CONFIRM,
) -> bool:
    r0 = single_target_trajectory_row(source_bit, 0, target_bit, horizon, eps)
    r1 = single_target_trajectory_row(source_bit, 1, target_bit, horizon, eps)
    return r0 != r1


def weak_bridge_cut_profile(eps: Q = EPS_CONFIRM) -> Mapping[str, object]:
    """Exact positive-capacity witnesses for every physical bipartition.

    For A->B at a horizon we require an allowed one-microbit intervention pair
    set(i=0), set(i=1), i in A, whose exact trajectory rows differ for at least
    one target bit j in B. This is sufficient to prove the full A->B finite
    probe capacity >0. The same horizon must have a witness in the reverse
    direction, matching X2's preregistered reciprocal-at-some-horizon rule.
    """
    pair_cache: Dict[Tuple[int, int, int], bool] = {}

    def witness(source: Sequence[int], target: Sequence[int], h: int):
        for i in source:
            for j in target:
                key = (i, j, h)
                if key not in pair_cache:
                    pair_cache[key] = pair_influence_positive_exact(i, j, h, eps)
                if pair_cache[key]:
                    return (i, j)
        return None

    cuts = []
    all_reciprocal = True
    for a, b in unique_bipartitions(6):
        by_h = {}
        reciprocal_some = False
        for h in HORIZONS:
            wab = witness(a, b, h)
            wba = witness(b, a, h)
            reciprocal = wab is not None and wba is not None
            reciprocal_some = reciprocal_some or reciprocal
            by_h[str(h)] = {
                "A_to_B_positive_exact": wab is not None,
                "B_to_A_positive_exact": wba is not None,
                "A_to_B_witness_bits": wab,
                "B_to_A_witness_bits": wba,
                "reciprocal_exact": reciprocal,
            }
        all_reciprocal = all_reciprocal and reciprocal_some
        cuts.append({
            "A_bits": a,
            "B_bits": b,
            "by_horizon": by_h,
            "reciprocal_at_some_preregistered_horizon": reciprocal_some,
        })

    return {
        "eps": eps,
        "horizons": HORIZONS,
        "n_cuts": len(cuts),
        "cuts": tuple(cuts),
        "probe_irreducible_all_cuts": bool(cuts) and all_reciprocal,
    }


def _one_step_target_distribution(
    source_bit: int,
    source_value: int,
    target_bits: Sequence[int],
    eps: Q,
) -> Mapping[Tuple[int, ...], Q]:
    out: Dict[Tuple[int, ...], Q] = defaultdict(F)
    for s, ps in _initial_uniform_after_set(source_bit, source_value).items():
        for ns, q in weak_bridge_kernel(s, eps).items():
            out[tuple(ns[i] for i in target_bits)] += ps * q
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("one-step output row not normalized")
    return dict(out)


def total_variation_exact(p: Mapping[object, Q], q: Mapping[object, Q]) -> Q:
    keys = set(p) | set(q)
    return sum((abs(p.get(k, F(0)) - q.get(k, F(0))) for k in keys), F(0)) / 2


def separating_cut_bridge_tv(eps: Q = EPS_CONFIRM) -> Mapping[str, Q]:
    """Exact strength witnesses across the X1 tape|LFSR fault line.

    Tape -> LFSR uses H2=0 vs H2=1 and targets all four LFSR bits.
    LFSR -> tape uses L1=0 vs L1=1 and targets (H1,H2).
    For this construction both one-step row distances are exactly eps.
    """
    tape0 = _one_step_target_distribution(1, 0, (2, 3, 4, 5), eps)
    tape1 = _one_step_target_distribution(1, 1, (2, 3, 4, 5), eps)
    lfsr0 = _one_step_target_distribution(2, 0, (0, 1), eps)
    lfsr1 = _one_step_target_distribution(2, 1, (0, 1), eps)
    return {
        "tape_to_lfsr_TV_exact": total_variation_exact(tape0, tape1),
        "lfsr_to_tape_TV_exact": total_variation_exact(lfsr0, lfsr1),
    }


def run_gate_x3() -> GateX3Result:
    # Predictive experiment is deliberately the exact X1 current-time joint.
    # X3 changes only prospective internal coupling. Thus current controlled
    # predictive content is held fixed while subject-integrity connectivity is
    # perturbed, isolating the failure mode of a binary cut gate.
    joint = product_predictive_joint()
    predictive_nontrivial = not exact_conditional_independence(joint)
    j_bits = cmi_state_future_given_current_bits(joint)
    lfsr_irrelevant_given_history = exact_future_independent_of_lfsr_given_history_current(joint)

    # Disconnected limit: exact X1 recurrence dynamics at eps=0.
    disconnected_profile = all_cut_probe_profile(6, product_step_fixed_y0)
    disconnected_irreducible = bool(disconnected_profile["probe_irreducible_all_cuts"])

    # Confirmatory weak bridge.
    weak_profile = weak_bridge_cut_profile(EPS_CONFIRM)
    weak_irreducible = bool(weak_profile["probe_irreducible_all_cuts"])
    tv = separating_cut_bridge_tv(EPS_CONFIRM)

    # Exact family identity on the separating cut. This is not a threshold or
    # fitted scaling law; the rows are generated symbolically with Fraction.
    eps_family = (F(1, 4), F(1, 16), F(1, 64), F(1, 256))
    family = {}
    family_identity = True
    for e in eps_family:
        t = separating_cut_bridge_tv(e)
        family[str(e)] = t
        family_identity = family_identity and (
            t["tape_to_lfsr_TV_exact"] == e and t["lfsr_to_tape_TV_exact"] == e
        )

    x2_disconnected_decision = predictive_nontrivial and disconnected_irreducible
    x2_weak_bridge_decision = predictive_nontrivial and weak_irreducible

    checks: Dict[str, object] = {
        "eps_confirmatory": EPS_CONFIRM,
        "predictive_joint_is_exact_X1_product": True,
        "predictive_nontrivial_exact": predictive_nontrivial,
        "J_product_bits_display": j_bits,
        "LFSR_irrelevant_given_history_current_exact": lfsr_irrelevant_given_history,
        "disconnected_eps0_probe_irreducible": disconnected_irreducible,
        "weak_bridge_probe_profile": weak_profile,
        "weak_bridge_probe_irreducible_all_cuts": weak_irreducible,
        "separating_cut_TV": tv,
        "separating_cut_TV_equals_eps_exact": (
            tv["tape_to_lfsr_TV_exact"] == EPS_CONFIRM
            and tv["lfsr_to_tape_TV_exact"] == EPS_CONFIRM
        ),
        "exact_TV_family": family,
        "exact_TV_identity_holds_on_family": family_identity,
        "X2_same_block_decision_at_eps0": x2_disconnected_decision,
        "X2_same_block_decision_at_eps_confirmatory": x2_weak_bridge_decision,
        "interpretation": (
            "X2's binary zero/nonzero all-cut criterion is exposed as a structural "
            "instability. The controlled predictive joint is held exactly fixed at "
            "the X1 Frankenstein product. At eps=0 the tape|LFSR product is rejected. "
            "At eps=1/64, every cut has exact reciprocal positive-capacity witnesses, "
            "so X2 admits the same declared block even though the direct bridge row "
            "distance across the original fault line is only eps in each direction. "
            "Because that distance is exactly eps for the bridge family, no binary "
            "capacity>0 rule can represent fault-line strength without an additional "
            "graded structural object. This does not establish where a subject boundary "
            "should lie and does not license a post-hoc epsilon threshold."
        ),
    }

    exposed = all([
        predictive_nontrivial,
        j_bits > 0,
        lfsr_irrelevant_given_history,
        not disconnected_irreducible,
        weak_irreducible,
        tv["tape_to_lfsr_TV_exact"] == EPS_CONFIRM,
        tv["lfsr_to_tape_TV_exact"] == EPS_CONFIRM,
        family_identity,
        not x2_disconnected_decision,
        x2_weak_bridge_decision,
    ])
    return GateX3Result(status="EXPOSED" if exposed else "FAIL", checks=checks)
