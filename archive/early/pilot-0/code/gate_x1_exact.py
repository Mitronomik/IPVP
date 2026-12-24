from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import log2
from typing import Dict, Mapping, Sequence, Tuple

from gate_r2x1_exact import (
    cmi_state_future_given_current_bits,
    exact_conditional_independence,
    history_shift_joint,
    independent_external_joint,
    lfsr4_step,
)
from gate_rf_h_exact import (
    Channel,
    exact_rows_stochastic,
    finite_channel,
    micro_codebook,
)

Q = F
BitState6 = Tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class GateX1Result:
    status: str
    checks: Mapping[str, object]


def product_predictive_joint() -> Dict[Tuple[Tuple[int, ...], int, int], Q]:
    """Product of the predictive passive history tape and an independent LFSR.

    At the evaluation time used by R2X1, H=(Y1,Y0), C=Y2, F=Y3.
    The four LFSR bits are independent uniform physical components. Since the
    LFSR map is a permutation, uniformity is preserved at every time.

    Returned internal state is Z=(H1,H2,L1,L2,L3,L4).
    """
    h_joint = history_shift_joint()
    out: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}
    for (h, current, future), ph in h_joint.items():
        for l in product((0, 1), repeat=4):
            z = tuple(h) + tuple(l)
            out[(z, current, future)] = ph * F(1, 16)
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("product predictive joint not normalized")
    return out


def project_joint_history(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> Dict[Tuple[Tuple[int, ...], int, int], Q]:
    out: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}
    for (z, c, f), p in joint.items():
        h = tuple(z[:2])
        out[(h, c, f)] = out.get((h, c, f), F(0)) + p
    return out


def project_joint_lfsr(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> Dict[Tuple[Tuple[int, ...], int, int], Q]:
    out: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}
    for (z, c, f), p in joint.items():
        l = tuple(z[2:])
        out[(l, c, f)] = out.get((l, c, f), F(0)) + p
    return out


def exact_future_independent_of_lfsr_given_history_current(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> bool:
    """Check F ⟂ L | H,C by exact cross-product equalities."""
    p_hc: Dict[Tuple[Tuple[int, int], int], Q] = {}
    p_lhc: Dict[Tuple[Tuple[int, ...], Tuple[int, int], int], Q] = {}
    p_fhc: Dict[Tuple[int, Tuple[int, int], int], Q] = {}
    p_lfhc: Dict[Tuple[Tuple[int, ...], int, Tuple[int, int], int], Q] = {}

    for (z, c, f), p in joint.items():
        h = (z[0], z[1])
        l = tuple(z[2:])
        p_hc[(h, c)] = p_hc.get((h, c), F(0)) + p
        p_lhc[(l, h, c)] = p_lhc.get((l, h, c), F(0)) + p
        p_fhc[(f, h, c)] = p_fhc.get((f, h, c), F(0)) + p
        p_lfhc[(l, f, h, c)] = p_lfhc.get((l, f, h, c), F(0)) + p

    hs = tuple(product((0, 1), repeat=2))
    ls = tuple(product((0, 1), repeat=4))
    for h in hs:
        for c in (0, 1):
            base = p_hc.get((h, c), F(0))
            for l in ls:
                for f in (0, 1):
                    lhs = p_lfhc.get((l, f, h, c), F(0)) * base
                    rhs = p_lhc.get((l, h, c), F(0)) * p_fhc.get((f, h, c), F(0))
                    if lhs != rhs:
                        return False
    return True


def cmi_lfsr_future_given_history_current_bits(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> float:
    """I(L;F | H,C), for numerical display after exact independence check."""
    p_hc: Dict[Tuple[Tuple[int, int], int], Q] = {}
    p_lhc: Dict[Tuple[Tuple[int, ...], Tuple[int, int], int], Q] = {}
    p_fhc: Dict[Tuple[int, Tuple[int, int], int], Q] = {}
    total = 0.0
    for (z, c, f), p in joint.items():
        h = (z[0], z[1]); l = tuple(z[2:])
        p_hc[(h, c)] = p_hc.get((h, c), F(0)) + p
        p_lhc[(l, h, c)] = p_lhc.get((l, h, c), F(0)) + p
        p_fhc[(f, h, c)] = p_fhc.get((f, h, c), F(0)) + p
    for (z, c, f), p in joint.items():
        if p == 0:
            continue
        h = (z[0], z[1]); l = tuple(z[2:])
        ratio = (p * p_hc[(h, c)]) / (p_lhc[(l, h, c)] * p_fhc[(f, h, c)])
        total += float(p) * log2(float(ratio))
    return total


def product_step_fixed_y0(s: BitState6) -> BitState6:
    """One physical step of tape × LFSR under fixed external drive Y=0.

    Tape: H1'=Y=0, H2'=H1.  LFSR evolves autonomously.
    The fixed drive is a recurrence-probe context, not a predictive experiment.
    """
    h1, h2, l1, l2, l3, l4 = s
    nl = lfsr4_step((l1, l2, l3, l4))
    return (0, h1, *nl)


def rows_all_equal(channel: Channel) -> bool:
    return exact_rows_stochastic(channel) and all(row == channel[0] for row in channel[1:])


def product_cut_channels() -> Mapping[str, object]:
    starts = tuple(product((0, 1), repeat=6))
    probs = tuple(F(1, 64) for _ in starts)

    # Disconnection witness: tape | LFSR.
    tape = (0, 1)
    lfsr = (2, 3, 4, 5)
    tape_to_lfsr, _ = finite_channel(
        starts, probs, micro_codebook(tape), lfsr, 1, product_step_fixed_y0
    )
    lfsr_to_tape, _ = finite_channel(
        starts, probs, micro_codebook(lfsr), tape, 1, product_step_fixed_y0
    )
    disconnect_zero = rows_all_equal(tape_to_lfsr) and rows_all_equal(lfsr_to_tape)

    # A full-system cut that passes through the autonomous LFSR loop:
    # A={L1}, B={H1,H2,L2,L3,L4}.  Both directional capacities are exactly
    # 1 bit.  We prove this from selected intervention rows rather than BA.
    a = (2,)
    b = (0, 1, 3, 4, 5)
    a_to_b, _ = finite_channel(
        starts, probs, micro_codebook(a), b, 1, product_step_fixed_y0
    )
    b_to_a, _ = finite_channel(
        starts, probs, micro_codebook(b), a, 1, product_step_fixed_y0
    )

    # micro_codebook(A): baseline, set L1=0, set L1=1.
    a0, a1 = a_to_b[1], a_to_b[2]
    a_disjoint = all(not (x > 0 and y > 0) for x, y in zip(a0, a1))

    # B ordering: baseline, H1 0/1, H2 0/1, L2 0/1, ...
    # L2 is global bit index 3, and is the third source bit in B -> rows 5,6.
    # L1' = L2, so those selected rows must be disjoint delta-support classes.
    b_l2_0, b_l2_1 = b_to_a[5], b_to_a[6]
    b_disjoint = all(not (x > 0 and y > 0) for x, y in zip(b_l2_0, b_l2_1))

    if not a_disjoint or not b_disjoint:
        raise AssertionError("preregistered LFSR cut did not yield disjoint code rows")

    return {
        "disconnect_cut": {"A_bits_tape": tape, "B_bits_lfsr": lfsr},
        "tape_to_lfsr_channel": tape_to_lfsr,
        "lfsr_to_tape_channel": lfsr_to_tape,
        "disconnect_C_tape_to_lfsr_bits_exact": F(0) if rows_all_equal(tape_to_lfsr) else None,
        "disconnect_C_lfsr_to_tape_bits_exact": F(0) if rows_all_equal(lfsr_to_tape) else None,
        "disconnect_E_probe_bits_exact": F(0) if disconnect_zero else None,
        "lfsr_loop_cut": {"A_bits": a, "B_bits": b},
        "lfsr_loop_A_to_B_channel": a_to_b,
        "lfsr_loop_B_to_A_channel": b_to_a,
        "lfsr_loop_A_code_rows_disjoint_exact": a_disjoint,
        "lfsr_loop_B_code_rows_disjoint_exact": b_disjoint,
        "lfsr_loop_C_A_to_B_bits_exact": F(1),
        "lfsr_loop_C_B_to_A_bits_exact": F(1),
        "lfsr_loop_E_probe_bits_exact": F(1),
    }


def run_gate_x1() -> GateX1Result:
    joint = product_predictive_joint()
    h_joint = project_joint_history(joint)
    l_joint = project_joint_lfsr(joint)

    j_product = cmi_state_future_given_current_bits(joint)
    j_history = cmi_state_future_given_current_bits(h_joint)
    j_lfsr = cmi_state_future_given_current_bits(l_joint)
    lfsr_external_indep = exact_conditional_independence(l_joint)
    lfsr_conditional_indep = exact_future_independent_of_lfsr_given_history_current(joint)
    j_lfsr_given_history = cmi_lfsr_future_given_history_current_bits(joint)
    cuts = product_cut_channels()

    # The exact product construction implies equality of J values; floating
    # logs are display-only, so compare at a strict numerical tolerance.
    j_preserved = abs(j_product - j_history) < 1e-15

    naive_conjunction = (
        j_product > 0
        and cuts["lfsr_loop_E_probe_bits_exact"] == 1
    )
    supports_disjoint = (
        j_history > 0
        and lfsr_external_indep
        and j_lfsr == 0.0
        and lfsr_conditional_indep
        and j_lfsr_given_history == 0.0
        and cuts["disconnect_E_probe_bits_exact"] == 0
    )

    checks: Dict[str, object] = {
        "joint_normalized_exact": sum(joint.values(), F(0)) == 1,
        "J_product_bits": j_product,
        "J_history_bits": j_history,
        "J_lfsr_external_bits": j_lfsr,
        "J_product_equals_history_numeric": j_preserved,
        "LFSR_external_conditional_independence_exact": lfsr_external_indep,
        "F_independent_of_LFSR_given_history_current_exact": lfsr_conditional_indep,
        "J_LFSR_future_given_history_current_bits": j_lfsr_given_history,
        "cut_profile": cuts,
        "naive_nonzero_predictive_and_some_nonzero_recurrence": naive_conjunction,
        "predictive_and_recurrent_supports_physically_disjoint": supports_disjoint,
        "interpretation": (
            "Counterexample to a naive conjunction of nonzero predictive relevance "
            "and nonzero recurrence somewhere in the same declared system. The full "
            "cut profile exposes a zero-capacity tape|LFSR separation, so this does "
            "not by itself refute a subject-integrity criterion that uses the full "
            "physical partition structure."
        ),
    }

    exposed = all([
        checks["joint_normalized_exact"],
        j_product > 0,
        j_history > 0,
        j_preserved,
        lfsr_external_indep,
        j_lfsr == 0.0,
        lfsr_conditional_indep,
        j_lfsr_given_history == 0.0,
        cuts["disconnect_E_probe_bits_exact"] == 0,
        cuts["lfsr_loop_E_probe_bits_exact"] == 1,
        naive_conjunction,
        supports_disjoint,
    ])
    return GateX1Result("EXPOSED" if exposed else "FAIL_TO_EXPOSE", checks)


if __name__ == "__main__":
    r = run_gate_x1()
    print("Gate X1:", r.status)
    print(f"  J_product: {r.checks['J_product_bits']:.15f} bits")
    print(f"  J_history: {r.checks['J_history_bits']:.15f} bits")
    print(f"  J_LFSR external: {r.checks['J_lfsr_external_bits']:.15f} bits")
    print("  E(tape|LFSR):", r.checks["cut_profile"]["disconnect_E_probe_bits_exact"], "bit")
    print("  E(L1|rest):", r.checks["cut_profile"]["lfsr_loop_E_probe_bits_exact"], "bit")
