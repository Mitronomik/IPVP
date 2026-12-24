from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from typing import Dict, Mapping, Sequence, Tuple

from gate_rf_h_exact import (
    HORIZONS_F,
    blahut_arimoto_capacity,
    finite_channel,
    intervention_changes_at_most_one_microbit,
    micro_codebook,
    ring_step,
)

Q = F
BitState4 = Tuple[int, int, int, int]
Cut = Tuple[Tuple[int, ...], Tuple[int, ...]]

STARTS: Tuple[BitState4, ...] = tuple(product((0, 1), repeat=4))
START_PROBS: Tuple[Q, ...] = tuple(F(1, 16) for _ in STARTS)
FINE_COMPONENTS = ((0,), (1,), (2,), (3,))
PAIRED_COMPONENTS = ((0, 1), (2, 3))
COARSE_CUT: Cut = ((0, 1), (2, 3))


def hidden_sink_step(s: BitState4) -> BitState4:
    """Reciprocal 0<->2 core with two one-way physical sink latches.

    x0' = x2
    x1' = x0
    x2' = x0
    x3' = x2

    At the micro-latch level x1 and x3 never influence the rest of the
    hardware.  If adjacent latches are grouped into macro-components
    A={x0,x1}, B={x2,x3}, the reciprocal x0<->x2 core crosses the only macro
    cut in both directions, hiding the internal sink-latch fault lines.
    """
    x0, x1, x2, x3 = s
    return (x2, x0, x0, x2)


def canonical_micro_bipartitions(n: int = 4) -> Tuple[Cut, ...]:
    """All unique nontrivial bipartitions, canonicalized by putting bit 0 in A."""
    universe = set(range(n))
    out = []
    for size_a in range(1, n):
        for tail in combinations(range(1, n), size_a - 1):
            a = tuple(sorted((0,) + tail))
            if len(a) == n:
                continue
            b = tuple(sorted(universe - set(a)))
            out.append((a, b))
    return tuple(out)


FINE_CUTS = canonical_micro_bipartitions(4)
EXPECTED_HIDDEN_SINK_BAD_CUTS = (
    ((0, 2), (1, 3)),
    ((0, 1, 2), (3,)),
    ((0, 2, 3), (1,)),
)


def channel_row_diversity_exact(channel) -> bool:
    return len(set(channel)) > 1


def direction_profile(step_fn, source: Sequence[int], target: Sequence[int], horizon: int) -> Mapping[str, object]:
    codebook = micro_codebook(source)
    channel, outputs = finite_channel(
        STARTS, START_PROBS, codebook, target, horizon, step_fn
    )
    row_diverse = channel_row_diversity_exact(channel)
    ba = blahut_arimoto_capacity(channel)
    return {
        "source_microbits": tuple(source),
        "target_microbits": tuple(target),
        "codebook": codebook,
        "micro_budget_exact": all(intervention_changes_at_most_one_microbit(u) for u in codebook),
        "channel": channel,
        "output_alphabet": outputs,
        "row_diversity_positive_exact": row_diverse,
        "capacity_total_bits": float(ba["capacity_bits"]),
        "capacity_rate_bits_per_step": float(ba["capacity_bits"]) / horizon,
        "capacity_gap_bits": float(ba["gap_bits"]),
        "capacity_converged": bool(ba["converged"]),
    }


def cut_profile(step_fn, cut: Cut) -> Mapping[str, object]:
    a, b = cut
    horizons: Dict[int, object] = {}
    any_reciprocal = False
    for h in HORIZONS_F:
        ab = direction_profile(step_fn, a, b, h)
        ba = direction_profile(step_fn, b, a, h)
        reciprocal = bool(
            ab["row_diversity_positive_exact"] and ba["row_diversity_positive_exact"]
        )
        any_reciprocal = any_reciprocal or reciprocal
        horizons[h] = {
            "A_to_B": ab,
            "B_to_A": ba,
            "reciprocal_exact": reciprocal,
            "E_probe_rate_bits_per_step": min(
                float(ab["capacity_rate_bits_per_step"]),
                float(ba["capacity_rate_bits_per_step"]),
            ),
        }
    return {
        "cut": cut,
        "horizons": horizons,
        "reciprocal_on_at_least_one_preregistered_horizon": any_reciprocal,
    }


def granularity_profile(step_fn, cuts: Sequence[Cut]) -> Mapping[str, object]:
    profiles: Dict[str, object] = {}
    bad = []
    all_budget_ok = True
    all_converged = True
    for cut in cuts:
        p = cut_profile(step_fn, cut)
        profiles[repr(cut)] = p
        if not p["reciprocal_on_at_least_one_preregistered_horizon"]:
            bad.append(cut)
        for h in HORIZONS_F:
            hp = p["horizons"][h]
            for d in ("A_to_B", "B_to_A"):
                all_budget_ok = all_budget_ok and bool(hp[d]["micro_budget_exact"])
                all_converged = all_converged and bool(hp[d]["capacity_converged"])
    return {
        "profiles": profiles,
        "all_cuts_reciprocal_within_preregistered_horizons": len(bad) == 0,
        "nonreciprocal_cuts": tuple(bad),
        "all_same_single_microbit_budget": all_budget_ok,
        "all_capacity_solvers_converged": all_converged,
    }


def shared_coarse_cut_channels_equal_exact(step_fn, fine_profile, coarse_profile) -> bool:
    key = repr(COARSE_CUT)
    fp = fine_profile["profiles"][key]
    cp = coarse_profile["profiles"][key]
    for h in HORIZONS_F:
        for d in ("A_to_B", "B_to_A"):
            if fp["horizons"][h][d]["channel"] != cp["horizons"][h][d]["channel"]:
                return False
    return True


@dataclass(frozen=True)
class GateF3Result:
    status: str
    checks: Mapping[str, object]


@lru_cache(maxsize=1)
def run_gate_f3() -> GateF3Result:
    ring_fine = granularity_profile(ring_step, FINE_CUTS)
    ring_coarse = granularity_profile(ring_step, (COARSE_CUT,))

    sink_fine = granularity_profile(hidden_sink_step, FINE_CUTS)
    sink_coarse = granularity_profile(hidden_sink_step, (COARSE_CUT,))

    ring_shared_exact = shared_coarse_cut_channels_equal_exact(ring_step, ring_fine, ring_coarse)
    sink_shared_exact = shared_coarse_cut_channels_equal_exact(hidden_sink_step, sink_fine, sink_coarse)

    expected_bad_exact = sink_fine["nonreciprocal_cuts"] == EXPECTED_HIDDEN_SINK_BAD_CUTS

    checks = {
        "definition": {
            "status": "physical granularity stress-test; no coordinate transformation",
            "physical_microcomponents": ("x0", "x1", "x2", "x3"),
            "fine_granularity": FINE_COMPONENTS,
            "paired_granularity": PAIRED_COMPONENTS,
            "fine_cut_count": len(FINE_CUTS),
            "paired_cut_count": 1,
            "horizons": HORIZONS_F,
            "initial_ensemble": "inherits RFH1 uniform distribution over all 16 physical microstates",
            "intervention_budget": "inherits RFH1: baseline or overwrite exactly one physical micro-latch in source component",
            "new_scalar": False,
            "coordinate_change": False,
        },
        "robust_ring_control": {
            "fine": ring_fine,
            "paired": ring_coarse,
            "shared_coarse_cut_channels_equal_exact": ring_shared_exact,
            "fine_verdict": bool(ring_fine["all_cuts_reciprocal_within_preregistered_horizons"]),
            "paired_verdict": bool(ring_coarse["all_cuts_reciprocal_within_preregistered_horizons"]),
        },
        "hidden_sink_adversarial_system": {
            "dynamics": "x0'=x2; x1'=x0; x2'=x0; x3'=x2",
            "fine": sink_fine,
            "paired": sink_coarse,
            "shared_coarse_cut_channels_equal_exact": sink_shared_exact,
            "expected_fine_nonreciprocal_cuts": EXPECTED_HIDDEN_SINK_BAD_CUTS,
            "fine_nonreciprocal_cuts_match_preregistration_exact": expected_bad_exact,
            "fine_verdict": bool(sink_fine["all_cuts_reciprocal_within_preregistered_horizons"]),
            "paired_verdict": bool(sink_coarse["all_cuts_reciprocal_within_preregistered_horizons"]),
            "qualitative_verdict_flips_with_physical_granularity": (
                not sink_fine["all_cuts_reciprocal_within_preregistered_horizons"]
                and sink_coarse["all_cuts_reciprocal_within_preregistered_horizons"]
            ),
        },
        "interpretation": {
            "physical_interventions_held_fixed": True,
            "coarse_analysis_is_projection_of_fine_cut_family_not_new_physics": True,
            "coarse_grouping_can_hide_internal_one_way_appendages": True,
            "factorization_problem_remains": True,
            "fundamental_recurrence_coordinate_not_validated": True,
            "does_not_select_an_optimal_granularity": True,
            "does_not_add_threshold_or_scalar": True,
        },
    }

    ring_pass = all([
        ring_fine["all_cuts_reciprocal_within_preregistered_horizons"],
        ring_coarse["all_cuts_reciprocal_within_preregistered_horizons"],
        ring_shared_exact,
        ring_fine["all_same_single_microbit_budget"],
        ring_coarse["all_same_single_microbit_budget"],
    ])
    sink_exposes = all([
        not sink_fine["all_cuts_reciprocal_within_preregistered_horizons"],
        sink_coarse["all_cuts_reciprocal_within_preregistered_horizons"],
        sink_shared_exact,
        expected_bad_exact,
        sink_fine["all_same_single_microbit_budget"],
        sink_coarse["all_same_single_microbit_budget"],
    ])
    status = "EXPOSED" if ring_pass and sink_exposes else "FAIL"
    return GateF3Result(status=status, checks=checks)


if __name__ == "__main__":
    r = run_gate_f3()
    print("Gate F3:", r.status)
    a = r.checks["robust_ring_control"]
    b = r.checks["hidden_sink_adversarial_system"]
    print("  ring fine/paired:", int(a["fine_verdict"]), int(a["paired_verdict"]))
    print("  hidden-sink fine/paired:", int(b["fine_verdict"]), int(b["paired_verdict"]))
    print("  hidden-sink bad fine cuts:", b["fine"]["nonreciprocal_cuts"])
