from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import log2
from typing import Dict, Mapping, Sequence, Tuple

from gate_rf_h_exact import (
    Channel,
    deterministic_binary_capacity_exact,
    exact_rows_stochastic,
    finite_channel,
    micro_codebook,
)

Q = F
BitState2 = Tuple[int, int]
BitState4 = Tuple[int, int, int, int]


@dataclass(frozen=True)
class GateR2X1Result:
    passed: bool
    checks: Mapping[str, object]


def identity_step(s: BitState2) -> BitState2:
    return s


def reset_step(s: BitState2) -> BitState2:
    return (0, 0)


def lfsr4_step(s: BitState4) -> BitState4:
    """Primitive 4-bit Fibonacci LFSR: x'=(x2,x3,x4,x1 xor x4).

    The all-zero state is fixed; every non-zero state belongs to a 15-cycle.
    """
    x1, x2, x3, x4 = s
    return (x2, x3, x4, x1 ^ x4)


def cycle_period(step_fn, start: Sequence[int], limit: int = 1000) -> int:
    seen: Dict[Tuple[int, ...], int] = {}
    s = tuple(start)
    for t in range(limit):
        if s in seen:
            return t - seen[s]
        seen[s] = t
        s = tuple(step_fn(s))
    raise RuntimeError("period limit exceeded")


def all_rows_equal(channel: Channel) -> bool:
    return all(row == channel[0] for row in channel[1:])


def exact_zero_capacity_by_equal_rows(channel: Channel) -> Q:
    if not exact_rows_stochastic(channel):
        raise ValueError("channel rows must be stochastic")
    if not all_rows_equal(channel):
        raise ValueError("rows are not equal; zero capacity not proven")
    return F(0)


def disjoint_binary_rows_capacity_exact(row0: Tuple[Q, ...], row1: Tuple[Q, ...]) -> Q:
    if sum(row0, F(0)) != 1 or sum(row1, F(0)) != 1:
        raise ValueError("rows must be stochastic")
    if any(a > 0 and b > 0 for a, b in zip(row0, row1)):
        raise ValueError("supports are not disjoint")
    return F(1)


def identity_reset_recurrence() -> Mapping[str, object]:
    starts = tuple(product((0, 1), repeat=2))
    probs = tuple(F(1, 4) for _ in starts)
    ux = micro_codebook((0,))
    uy = micro_codebook((1,))
    out: Dict[str, object] = {}
    for name, step in (("identity", identity_step), ("reset", reset_step)):
        x_to_y, _ = finite_channel(starts, probs, ux, (1,), 1, step)
        y_to_x, _ = finite_channel(starts, probs, uy, (0,), 1, step)
        cx = exact_zero_capacity_by_equal_rows(x_to_y)
        cy = exact_zero_capacity_by_equal_rows(y_to_x)
        out[name] = {
            "X_to_Y_channel": x_to_y,
            "Y_to_X_channel": y_to_x,
            "C_X_to_Y_bits_exact": cx,
            "C_Y_to_X_bits_exact": cy,
            "E_probe_bits_exact": min(cx, cy),
        }
    return out


def history_shift_joint() -> Dict[Tuple[Tuple[int, int], int, int], Q]:
    """Exact S1 HMM joint for a length-2 passive history shift register.

    At evaluation time t=2:
      H2=(Y1,Y0), current interface C2=Y2, future F=Y3.
    W0 is uniform. Q_W and Q_Y both have persistence/correctness 3/4.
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
                                    k = ((y1, y0), y2, y3)
                                    out[k] = out.get(k, F(0)) + pw0 * py0 * pw1 * py1 * pw2 * py2 * pw3 * py3
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("history-shift joint not normalized")
    return out


def cmi_state_future_given_current_bits(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> float:
    p_c: Dict[int, Q] = {}
    p_zc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    for (z, c, future), p in joint.items():
        p_c[c] = p_c.get(c, F(0)) + p
        p_zc[(z, c)] = p_zc.get((z, c), F(0)) + p
        p_fc[(future, c)] = p_fc.get((future, c), F(0)) + p
    total = 0.0
    for (z, c, future), p in joint.items():
        if p == 0:
            continue
        ratio = (p * p_c[c]) / (p_zc[(z, c)] * p_fc[(future, c)])
        total += float(p) * log2(float(ratio))
    return total


def conditional_future_prob(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q],
    z: Tuple[int, ...],
    current: int,
    future_value: int = 1,
) -> Q:
    denom = F(0)
    numer = F(0)
    for (zz, c, f), p in joint.items():
        if zz == z and c == current:
            denom += p
            if f == future_value:
                numer += p
    if denom == 0:
        raise ValueError("conditioning event has zero probability")
    return numer / denom


def history_shift_recurrence() -> Mapping[str, object]:
    # Internal shift state H=(H1,H2), with H1'=external Y and H2'=H1.
    # Intervention on H1 affects H2'; intervention on H2 cannot affect H1'.
    h1_to_h2: Channel = ((F(1), F(0)), (F(0), F(1)))
    h2_to_h1: Channel = ((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)))
    c12 = deterministic_binary_capacity_exact(h1_to_h2)
    c21 = deterministic_binary_capacity_exact(h2_to_h1)
    return {
        "H1_to_H2_channel": h1_to_h2,
        "H2_to_H1_channel": h2_to_h1,
        "C_H1_to_H2_bits_exact": c12,
        "C_H2_to_H1_bits_exact": c21,
        "E_probe_bits_exact": min(c12, c21),
    }


def independent_external_joint(
    internal_probs: Mapping[Tuple[int, ...], Q],
) -> Dict[Tuple[Tuple[int, ...], int, int], Q]:
    """Product joint P(Z)P(Y_t,Y_{t+1}) for the stationary S1 environment.

    The external pair is computed exactly by marginalizing W_t,W_{t+1}.
    """
    ext: Dict[Tuple[int, int], Q] = {}
    for wt in (0, 1):
        pwt = F(1, 2)
        for yt in (0, 1):
            pyt = F(3, 4) if yt == wt else F(1, 4)
            for wn in (0, 1):
                pwn = F(3, 4) if wn == wt else F(1, 4)
                for yn in (0, 1):
                    pyn = F(3, 4) if yn == wn else F(1, 4)
                    ext[(yt, yn)] = ext.get((yt, yn), F(0)) + pwt * pyt * pwn * pyn
    if sum(ext.values(), F(0)) != 1:
        raise AssertionError("external joint not normalized")
    if sum(internal_probs.values(), F(0)) != 1:
        raise AssertionError("internal distribution not normalized")
    out: Dict[Tuple[Tuple[int, ...], int, int], Q] = {}
    for z, pz in internal_probs.items():
        for (yt, yn), pe in ext.items():
            out[(tuple(z), yt, yn)] = pz * pe
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("product joint not normalized")
    return out


def exact_conditional_independence(
    joint: Mapping[Tuple[Tuple[int, ...], int, int], Q]
) -> bool:
    p_c: Dict[int, Q] = {}
    p_zc: Dict[Tuple[Tuple[int, ...], int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    for (z, c, f), p in joint.items():
        p_c[c] = p_c.get(c, F(0)) + p
        p_zc[(z, c)] = p_zc.get((z, c), F(0)) + p
        p_fc[(f, c)] = p_fc.get((f, c), F(0)) + p
    zs = sorted({z for z, _, _ in joint}, key=repr)
    cs = sorted({c for _, c, _ in joint})
    fs = sorted({f for _, _, f in joint})
    for z in zs:
        for c in cs:
            for f in fs:
                p = joint.get((z, c, f), F(0))
                if p * p_c.get(c, F(0)) != p_zc.get((z, c), F(0)) * p_fc.get((f, c), F(0)):
                    return False
    return True


def lfsr_recurrence_pi1_exact() -> Mapping[str, object]:
    starts = tuple(product((0, 1), repeat=4))
    probs = tuple(F(1, 16) for _ in starts)
    side_a = (0,)
    side_b = (1, 2, 3)
    code_a = micro_codebook(side_a)
    code_b = micro_codebook(side_b)
    a_to_b, _ = finite_channel(starts, probs, code_a, side_b, 1, lfsr4_step)
    b_to_a, _ = finite_channel(starts, probs, code_b, side_a, 1, lfsr4_step)

    # A->B exact proof: rows are [baseline, do(x1=0), do(x1=1)].
    # The two set rows have disjoint support and baseline is their exact 1/2 mixture.
    row_base, row0, row1 = a_to_b
    mixture_ok = all(row_base[j] == (row0[j] + row1[j]) / 2 for j in range(len(row_base)))
    c_ab = disjoint_binary_rows_capacity_exact(row0, row1)
    if not mixture_ok:
        raise AssertionError("baseline is not the expected redundant mixture")

    # B->A exact proof: codebook contains do(x2=0) and do(x2=1), giving
    # disjoint output rows; target alphabet is one bit, so capacity <=1.
    # micro_codebook((1,2,3)) ordering: baseline, x2=0, x2=1, ...
    brow0, brow1 = b_to_a[1], b_to_a[2]
    c_ba = disjoint_binary_rows_capacity_exact(brow0, brow1)
    if len(b_to_a[0]) != 2:
        raise AssertionError("B->A target alphabet must be binary")

    return {
        "pi1": {"A_bits": side_a, "B_bits": side_b},
        "A_to_B_channel": a_to_b,
        "B_to_A_channel": b_to_a,
        "A_baseline_redundant_mixture_exact": mixture_ok,
        "C_A_to_B_bits_exact": c_ab,
        "C_B_to_A_bits_exact": c_ba,
        "E_probe_T1_bits_exact": min(c_ab, c_ba),
    }


def run_gate_r2x1() -> GateR2X1Result:
    checks: Dict[str, object] = {}

    # 1) Reset/identity: neither cross-cut recurrence nor external predictive relevance.
    ir = identity_reset_recurrence()
    checks["identity_reset_recurrence"] = ir

    uniform_4 = {tuple(s): F(1, 4) for s in product((0, 1), repeat=2)}
    joint_id = independent_external_joint(uniform_4)
    id_indep = exact_conditional_independence(joint_id)
    id_j = cmi_state_future_given_current_bits(joint_id)
    # Reset state at evaluation is deterministically (0,0).
    joint_reset = independent_external_joint({(0, 0): F(1)})
    reset_indep = exact_conditional_independence(joint_reset)
    reset_j = cmi_state_future_given_current_bits(joint_reset)
    checks["identity_reset_prediction"] = {
        "identity_conditional_independence_exact": id_indep,
        "identity_J_bits": id_j,
        "reset_conditional_independence_exact": reset_indep,
        "reset_J_bits": reset_j,
    }

    # 2) Passive history shift: predictive but one-way, hence E_probe=0.
    h_joint = history_shift_joint()
    h_j = cmi_state_future_given_current_bits(h_joint)
    h_rec = history_shift_recurrence()
    witness_00 = conditional_future_prob(h_joint, (0, 0), 0, 1)
    witness_11 = conditional_future_prob(h_joint, (1, 1), 0, 1)
    checks["history_shift"] = {
        "joint_normalized_exact": sum(h_joint.values(), F(0)) == 1,
        "predictive_dependence_exact": not exact_conditional_independence(h_joint),
        "witness_P_Y3eq1_given_H00_Y2eq0": witness_00,
        "witness_P_Y3eq1_given_H11_Y2eq0": witness_11,
        "witness_differs_exact": witness_00 != witness_11,
        "J_shift_bits": h_j,
        "recurrence": h_rec,
        "predictive_but_not_reciprocal": h_j > 0 and h_rec["E_probe_bits_exact"] == 0,
    }

    # 3) Autonomous LFSR: reciprocal internal recurrence, but no relevance to
    # an independent external S1 environment.
    periods = {tuple(s): cycle_period(lfsr4_step, s) for s in product((0, 1), repeat=4)}
    lfsr_cycle_ok = periods[(0, 0, 0, 0)] == 1 and all(
        periods[s] == 15 for s in periods if s != (0, 0, 0, 0)
    )
    uniform_16 = {tuple(s): F(1, 16) for s in product((0, 1), repeat=4)}
    l_joint = independent_external_joint(uniform_16)
    l_indep = exact_conditional_independence(l_joint)
    l_j = cmi_state_future_given_current_bits(l_joint)
    l_rec = lfsr_recurrence_pi1_exact()
    checks["lfsr"] = {
        "primitive_cycle_structure_exact": lfsr_cycle_ok,
        "zero_state_period": periods[(0, 0, 0, 0)],
        "nonzero_periods": tuple(sorted({p for s, p in periods.items() if s != (0, 0, 0, 0)})),
        "external_conditional_independence_exact": l_indep,
        "J_external_bits": l_j,
        "recurrence": l_rec,
        "reciprocal_but_not_external_predictive": l_indep and l_j == 0.0 and l_rec["E_probe_T1_bits_exact"] == 1,
    }

    passed = all([
        ir["identity"]["E_probe_bits_exact"] == 0,
        ir["reset"]["E_probe_bits_exact"] == 0,
        id_indep and id_j == 0.0,
        reset_indep and reset_j == 0.0,
        checks["history_shift"]["predictive_but_not_reciprocal"],
        lfsr_cycle_ok,
        checks["lfsr"]["reciprocal_but_not_external_predictive"],
    ])
    return GateR2X1Result(bool(passed), checks)


if __name__ == "__main__":
    r = run_gate_r2x1()
    print("Gate R2X1:", "PASS" if r.passed else "FAIL")
