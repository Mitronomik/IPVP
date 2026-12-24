from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from typing import Dict, Mapping, Sequence, Tuple

from gate_rf_h_exact import finite_channel, micro_codebook, exact_rows_stochastic
from gate_r2x1_exact import (
    cmi_state_future_given_current_bits,
    exact_conditional_independence,
    history_shift_joint,
    independent_external_joint,
    lfsr4_step,
)
from gate_x1_exact import product_predictive_joint, product_step_fixed_y0

Q = F
Channel = Tuple[Tuple[Q, ...], ...]
HORIZONS = (1, 2, 4)


@dataclass(frozen=True)
class GateX2Result:
    status: str
    checks: Mapping[str, object]


def unique_bipartitions(n: int) -> Tuple[Tuple[Tuple[int, ...], Tuple[int, ...]], ...]:
    """All nontrivial bipartitions, counted once via the convention 0 in A."""
    if n < 2:
        return tuple()
    vertices = tuple(range(n))
    out = []
    for r in range(1, n):
        for a in combinations(vertices, r):
            if 0 not in a:
                continue
            b = tuple(i for i in vertices if i not in a)
            out.append((tuple(a), b))
    return tuple(out)


def channel_capacity_positive_exact(channel: Channel) -> bool:
    """For a finite DMC, capacity is zero iff all input rows are identical."""
    if not exact_rows_stochastic(channel):
        raise ValueError("channel rows must be exactly stochastic")
    return any(row != channel[0] for row in channel[1:])


def all_cut_probe_profile(
    n_bits: int,
    step_fn,
    horizons: Sequence[int] = HORIZONS,
) -> Mapping[str, object]:
    """Exact zero/nonzero reciprocal probe profile over all bipartitions.

    Recurrence probing follows the frozen Pilot-0 finite-channel convention:
    uniform microstate ensemble, one-microbit overwrite codebook, and complete
    target trajectories at preregistered horizons. No BA or threshold is used;
    only the exact theorem C=0 iff all channel rows are identical.
    """
    starts = tuple(product((0, 1), repeat=n_bits))
    probs = tuple(F(1, 2 ** n_bits) for _ in starts)

    cut_rows = []
    all_cuts_reciprocal = True
    for a, b in unique_bipartitions(n_bits):
        by_h = {}
        reciprocal_at_some_h = False
        for h in horizons:
            a_to_b, _ = finite_channel(starts, probs, micro_codebook(a), b, h, step_fn)
            b_to_a, _ = finite_channel(starts, probs, micro_codebook(b), a, h, step_fn)
            ab_pos = channel_capacity_positive_exact(a_to_b)
            ba_pos = channel_capacity_positive_exact(b_to_a)
            reciprocal = ab_pos and ba_pos
            reciprocal_at_some_h = reciprocal_at_some_h or reciprocal
            by_h[str(h)] = {
                "A_to_B_positive_exact": ab_pos,
                "B_to_A_positive_exact": ba_pos,
                "reciprocal_exact": reciprocal,
            }
        all_cuts_reciprocal = all_cuts_reciprocal and reciprocal_at_some_h
        cut_rows.append({
            "A_bits": a,
            "B_bits": b,
            "by_horizon": by_h,
            "reciprocal_at_some_preregistered_horizon": reciprocal_at_some_h,
        })

    return {
        "horizons": tuple(horizons),
        "n_cuts": len(cut_rows),
        "cuts": tuple(cut_rows),
        "probe_irreducible_all_cuts": bool(cut_rows) and all_cuts_reciprocal,
    }


def passive_shift_step_y0(s: Tuple[int, int]) -> Tuple[int, int]:
    h1, h2 = s
    return (0, h1)


def integrated_predictor_step_y0(s: Tuple[int, int]) -> Tuple[int, int]:
    """Driven recurrent predictor under fixed recurrence-probe input Y=0.

    General update is A' = Y xor B, B' = A.  At Y=0 this is a reciprocal swap.
    """
    a, b = s
    return (b, a)


def integrated_predictor_joint_t2() -> Dict[Tuple[Tuple[int, int], int, int], Q]:
    """Exact S1 predictive joint at t=2 for the recurrent predictor.

    A0=B0=0, then A_{t+1}=Y_t xor B_t and B_{t+1}=A_t.
    Hence at t=2, (A2,B2)=(Y1,Y0), but this is derived by enumeration rather
    than assumed. Current interface is Y2 and future is Y3.
    """
    out: Dict[Tuple[Tuple[int, int], int, int], Q] = {}
    for w0 in (0, 1):
        pw0 = F(1, 2)
        for y0 in (0, 1):
            py0 = F(3, 4) if y0 == w0 else F(1, 4)
            for w1 in (0, 1):
                pw1 = F(3, 4) if w1 == w0 else F(1, 4)
                for y1 in (0, 1):
                    py1 = F(3, 4) if y1 == w1 else F(1, 4)
                    for w2 in (0, 1):
                        pw2 = F(3, 4) if w2 == w1 else F(1, 4)
                        for y2 in (0, 1):
                            py2 = F(3, 4) if y2 == w2 else F(1, 4)
                            for w3 in (0, 1):
                                pw3 = F(3, 4) if w3 == w2 else F(1, 4)
                                for y3 in (0, 1):
                                    py3 = F(3, 4) if y3 == w3 else F(1, 4)
                                    a = 0
                                    b = 0
                                    a, b = y0 ^ b, a
                                    a, b = y1 ^ b, a
                                    k = ((a, b), y2, y3)
                                    out[k] = out.get(k, F(0)) + (
                                        pw0 * py0 * pw1 * py1 * pw2 * py2 * pw3 * py3
                                    )
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("integrated predictor joint not normalized")
    return out


def lfsr_external_predictive_joint():
    internal = {tuple(x): F(1, 16) for x in product((0, 1), repeat=4)}
    return independent_external_joint(internal)


def system_summary(name: str, joint, n_bits: int, step_fn) -> Mapping[str, object]:
    predictive_independence = exact_conditional_independence(joint)
    j_bits = cmi_state_future_given_current_bits(joint)
    cut_profile = all_cut_probe_profile(n_bits, step_fn)
    predictive_nontrivial = not predictive_independence
    probe_irreducible = bool(cut_profile["probe_irreducible_all_cuts"])
    subject_core_candidate = predictive_nontrivial and probe_irreducible
    return {
        "name": name,
        "predictive_conditional_independence_exact": predictive_independence,
        "predictive_nontrivial_exact": predictive_nontrivial,
        "J_bits_display": j_bits,
        "cut_profile": cut_profile,
        "probe_irreducible_all_cuts": probe_irreducible,
        "subject_core_candidate": subject_core_candidate,
    }


def run_gate_x2() -> GateX2Result:
    shift_joint = history_shift_joint()
    lfsr_joint = lfsr_external_predictive_joint()
    frank_joint = product_predictive_joint()
    integrated_joint = integrated_predictor_joint_t2()

    shift = system_summary("passive_shift", shift_joint, 2, passive_shift_step_y0)
    lfsr = system_summary("independent_lfsr", lfsr_joint, 4, lfsr4_step)
    frankenstein = system_summary("frankenstein_product", frank_joint, 6, product_step_fixed_y0)
    integrated = system_summary("integrated_recurrent_predictor", integrated_joint, 2, integrated_predictor_step_y0)

    # Predictive twin check: at t=2 the recurrent predictor carries exactly the
    # same controlled predictive state (Y1,Y0) as the frozen passive shift tape.
    predictive_twin_joint_exact = integrated_joint == shift_joint
    predictive_twin_j_numeric = abs(integrated["J_bits_display"] - shift["J_bits_display"]) < 1e-15

    # Preregistered quadrant pattern and X1 rejection.
    expected_pattern = {
        "passive_shift": (True, False, False),
        "independent_lfsr": (False, True, False),
        "frankenstein_product": (True, False, False),
        "integrated_recurrent_predictor": (True, True, True),
    }
    observed = {
        s["name"]: (
            s["predictive_nontrivial_exact"],
            s["probe_irreducible_all_cuts"],
            s["subject_core_candidate"],
        )
        for s in (shift, lfsr, frankenstein, integrated)
    }
    pattern_matches = observed == expected_pattern

    # Specific delayed-LFSR check: the all-cut profile must not be falsely
    # rejected by T=1 masking alone; the preregistered horizon set rescues it.
    lfsr_has_t1_masked_cut = any(
        (not row["by_horizon"]["1"]["reciprocal_exact"])
        and row["reciprocal_at_some_preregistered_horizon"]
        for row in lfsr["cut_profile"]["cuts"]
    )

    checks: Dict[str, object] = {
        "horizons": HORIZONS,
        "definition": {
            "predictive": "exact failure of Z ⟂ F | B in the frozen controlled-prediction experiment",
            "probe_irreducible": "for every nontrivial physical bipartition, reciprocal finite probe capacity is positive at at least one preregistered horizon",
            "subject_core_candidate": "predictive AND probe_irreducible on the same predeclared physical component set",
            "status": "Pilot-0 structural diagnostic only; not a consciousness coordinate and not a novelty claim",
        },
        "passive_shift": shift,
        "independent_lfsr": lfsr,
        "frankenstein_product": frankenstein,
        "integrated_recurrent_predictor": integrated,
        "integrated_predictive_joint_equals_passive_shift_exact": predictive_twin_joint_exact,
        "integrated_J_equals_passive_shift_numeric": predictive_twin_j_numeric,
        "lfsr_has_T1_masking_but_reciprocity_at_later_preregistered_horizon": lfsr_has_t1_masked_cut,
        "expected_pattern": expected_pattern,
        "observed_pattern": observed,
        "pattern_matches_preregistration": pattern_matches,
        "interpretation": (
            "A zero/nonzero full-cut structural gate rejects the passive predictor, "
            "the recurrence-only LFSR, and the disconnected Frankenstein product, "
            "while admitting a two-component recurrent predictor with exactly the "
            "same predictive state as the passive shift twin. This is a Pilot-0 "
            "diagnostic derived from standard causal irreducibility/strong-connectivity "
            "ideas, not a new scalar or a solved subject-boundary theory."
        ),
    }

    passed = all([
        predictive_twin_joint_exact,
        predictive_twin_j_numeric,
        pattern_matches,
        lfsr_has_t1_masked_cut,
        integrated["J_bits_display"] > 0,
        integrated["probe_irreducible_all_cuts"],
        not shift["probe_irreducible_all_cuts"],
        lfsr["probe_irreducible_all_cuts"],
        not lfsr["predictive_nontrivial_exact"],
        not frankenstein["probe_irreducible_all_cuts"],
    ])
    return GateX2Result(status="PASS" if passed else "FAIL", checks=checks)
