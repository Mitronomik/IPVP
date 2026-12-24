from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import log2
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

Q = F
BitState2 = Tuple[int, int]
BitState4 = Tuple[int, int, int, int]
Intervention = Tuple[str, int | None, int | None]
Trajectory = Tuple[Tuple[int, ...], ...]
Channel = Tuple[Tuple[Q, ...], ...]

HORIZONS_F = (1, 2, 4)
CAP_TOL = 1e-10


@dataclass(frozen=True)
class GateRFHResult:
    gate_r_passed: bool
    gate_f_passed: bool
    history_control_passed: bool
    checks: Mapping[str, object]


def apply_intervention(state: Sequence[int], intervention: Intervention) -> Tuple[int, ...]:
    kind, idx, val = intervention
    state = tuple(state)
    if kind == "baseline":
        if idx is not None or val is not None:
            raise ValueError("baseline must not carry bit/value")
        return state
    if kind != "set" or idx is None or val not in (0, 1):
        raise ValueError(f"invalid intervention: {intervention}")
    if not 0 <= idx < len(state):
        raise IndexError(idx)
    out = list(state)
    out[idx] = int(val)
    return tuple(out)


def micro_codebook(source_bits: Iterable[int]) -> Tuple[Intervention, ...]:
    bits = tuple(source_bits)
    return (("baseline", None, None),) + tuple(
        ("set", i, v) for i in bits for v in (0, 1)
    )


def intervention_changes_at_most_one_microbit(intervention: Intervention) -> bool:
    kind, idx, val = intervention
    return (kind == "baseline" and idx is None and val is None) or (
        kind == "set" and idx is not None and val in (0, 1)
    )


def ff_step(s: BitState2) -> BitState2:
    x, y = s
    return (x, x)


def reciprocal_step(s: BitState2) -> BitState2:
    x, y = s
    return (y, x)


def ring_step(s: BitState4) -> BitState4:
    x1, x2, x3, x4 = s
    return (x4, x1, x2, x3)


def output_trajectory(
    start: Sequence[int],
    intervention: Intervention,
    target_bits: Sequence[int],
    horizon: int,
    step_fn,
) -> Trajectory:
    s = apply_intervention(start, intervention)
    traj: List[Tuple[int, ...]] = []
    for _ in range(horizon):
        s = step_fn(s)
        traj.append(tuple(s[i] for i in target_bits))
    return tuple(traj)


def finite_channel(
    starts: Sequence[Sequence[int]],
    start_probs: Sequence[Q],
    interventions: Sequence[Intervention],
    target_bits: Sequence[int],
    horizon: int,
    step_fn,
) -> Tuple[Channel, Tuple[Trajectory, ...]]:
    if len(starts) != len(start_probs):
        raise ValueError("starts and start_probs mismatch")
    if sum(start_probs, F(0)) != 1:
        raise ValueError("start_probs must sum exactly to one")

    row_maps: List[Dict[Trajectory, Q]] = []
    outputs = set()
    for u in interventions:
        dist: Dict[Trajectory, Q] = {}
        for s, ps in zip(starts, start_probs):
            tr = output_trajectory(s, u, target_bits, horizon, step_fn)
            dist[tr] = dist.get(tr, F(0)) + ps
        if sum(dist.values(), F(0)) != 1:
            raise AssertionError("channel row not stochastic")
        row_maps.append(dist)
        outputs.update(dist)

    out_order = tuple(sorted(outputs, key=repr))
    rows = tuple(
        tuple(dist.get(out, F(0)) for out in out_order)
        for dist in row_maps
    )
    return rows, out_order


def exact_rows_stochastic(channel: Channel) -> bool:
    return all(sum(row, F(0)) == 1 for row in channel)


def mutual_information_bits(channel: Channel, p_x: Sequence[float]) -> float:
    m = len(channel)
    if len(p_x) != m:
        raise ValueError("input distribution size mismatch")
    q_y = [
        sum(p_x[i] * float(channel[i][j]) for i in range(m))
        for j in range(len(channel[0]))
    ]
    total = 0.0
    for i in range(m):
        for j, wq in enumerate(channel[i]):
            w = float(wq)
            if w > 0.0 and p_x[i] > 0.0:
                total += p_x[i] * w * log2(w / q_y[j])
    return total


def blahut_arimoto_capacity(
    channel: Channel,
    tol: float = CAP_TOL,
    max_iter: int = 100_000,
) -> Mapping[str, object]:
    """Pure-Python BA for a finite DMC.

    Returns an achievable lower bound, standard max-divergence upper bound,
    input distribution, and convergence gap in bits.
    """
    if not channel or not channel[0]:
        raise ValueError("empty channel")
    if not exact_rows_stochastic(channel):
        raise ValueError("channel rows must be exactly stochastic")

    m = len(channel)
    p = [1.0 / m] * m
    lower = 0.0
    upper = float("inf")

    for it in range(max_iter):
        q = [
            sum(p[i] * float(channel[i][j]) for i in range(m))
            for j in range(len(channel[0]))
        ]
        divergences: List[float] = []
        for i in range(m):
            d = 0.0
            for j, wq in enumerate(channel[i]):
                w = float(wq)
                if w > 0.0:
                    if q[j] <= 0.0:
                        raise ArithmeticError("positive W with zero output mixture")
                    d += w * log2(w / q[j])
            divergences.append(d)

        lower = sum(p[i] * divergences[i] for i in range(m))
        upper = max(divergences)
        gap = upper - lower
        if gap < tol:
            return {
                "capacity_bits": lower,
                "upper_bound_bits": upper,
                "gap_bits": gap,
                "iterations": it,
                "input_distribution": tuple(p),
                "converged": True,
            }

        weights = [p[i] * (2.0 ** divergences[i]) for i in range(m)]
        z = sum(weights)
        if z == 0.0:
            raise ArithmeticError("BA normalization vanished")
        p = [x / z for x in weights]

    return {
        "capacity_bits": lower,
        "upper_bound_bits": upper,
        "gap_bits": upper - lower,
        "iterations": max_iter,
        "input_distribution": tuple(p),
        "converged": False,
    }


def deterministic_binary_capacity_exact(channel: Channel) -> Q:
    """Exact capacity for the two Gate-R channels only.

    Identity/complement deterministic binary channel -> 1 bit.
    Equal rows -> 0 bit. Any other channel is intentionally rejected rather
    than silently approximated under an 'exact' label.
    """
    if len(channel) != 2:
        raise ValueError("expected binary input")
    if channel[0] == channel[1]:
        return F(0)
    # For the preregistered Gate-R channels each row must be a distinct delta.
    deltas = []
    for row in channel:
        ones = [j for j, p in enumerate(row) if p == 1]
        zeros_ok = all(p in (0, 1) for p in row)
        if not zeros_ok or len(ones) != 1:
            raise ValueError("not a deterministic delta-row binary channel")
        deltas.append(ones[0])
    if deltas[0] == deltas[1]:
        return F(0)
    return F(1)


def gate_r_channels() -> Mapping[str, object]:
    starts = tuple(product((0, 1), repeat=2))
    probs = tuple(F(1, 4) for _ in starts)
    u_x = (("set", 0, 0), ("set", 0, 1))
    u_y = (("set", 1, 0), ("set", 1, 1))

    ff_xy, _ = finite_channel(starts, probs, u_x, (1,), 1, ff_step)
    ff_yx, _ = finite_channel(starts, probs, u_y, (0,), 1, ff_step)
    rec_xy, _ = finite_channel(starts, probs, u_x, (1,), 1, reciprocal_step)
    rec_yx, _ = finite_channel(starts, probs, u_y, (0,), 1, reciprocal_step)

    c_ff_xy = deterministic_binary_capacity_exact(ff_xy)
    c_ff_yx = deterministic_binary_capacity_exact(ff_yx)
    c_rec_xy = deterministic_binary_capacity_exact(rec_xy)
    c_rec_yx = deterministic_binary_capacity_exact(rec_yx)

    return {
        "ff_X_to_Y_channel": ff_xy,
        "ff_Y_to_X_channel": ff_yx,
        "reciprocal_X_to_Y_channel": rec_xy,
        "reciprocal_Y_to_X_channel": rec_yx,
        "ff_C_X_to_Y_bits_exact": c_ff_xy,
        "ff_C_Y_to_X_bits_exact": c_ff_yx,
        "ff_E_probe_bits_exact": min(c_ff_xy, c_ff_yx),
        "reciprocal_C_X_to_Y_bits_exact": c_rec_xy,
        "reciprocal_C_Y_to_X_bits_exact": c_rec_yx,
        "reciprocal_E_probe_bits_exact": min(c_rec_xy, c_rec_yx),
    }


def gate_f_profiles() -> Mapping[str, object]:
    starts: Tuple[BitState4, ...] = tuple(product((0, 1), repeat=4))
    probs = tuple(F(1, 16) for _ in starts)
    cuts = {
        "pi1": ((0,), (1, 2, 3)),
        "pi2": ((0, 1), (2, 3)),
    }

    all_budget_ok = True
    all_rows_stochastic = True
    all_converged = True
    profiles: Dict[str, object] = {}

    for cut_name, (side_a, side_b) in cuts.items():
        cut_out: Dict[str, object] = {}
        for h in HORIZONS_F:
            h_out: Dict[str, object] = {}
            directional_caps = []
            for direction, source, target in (
                ("A_to_B", side_a, side_b),
                ("B_to_A", side_b, side_a),
            ):
                codebook = micro_codebook(source)
                budget_ok = all(intervention_changes_at_most_one_microbit(u) for u in codebook)
                channel, outputs = finite_channel(
                    starts, probs, codebook, target, h, ring_step
                )
                rows_ok = exact_rows_stochastic(channel)
                ba = blahut_arimoto_capacity(channel)
                cap_total = float(ba["capacity_bits"])
                cap_rate = cap_total / h
                directional_caps.append(cap_rate)

                all_budget_ok = all_budget_ok and budget_ok
                all_rows_stochastic = all_rows_stochastic and rows_ok
                all_converged = all_converged and bool(ba["converged"]) and float(ba["gap_bits"]) < CAP_TOL

                h_out[direction] = {
                    "source_bits": tuple(source),
                    "target_bits": tuple(target),
                    "codebook": codebook,
                    "codebook_size": len(codebook),
                    "micro_budget_ok": budget_ok,
                    "channel_rows_stochastic_exact": rows_ok,
                    "output_alphabet_size": len(outputs),
                    "capacity_total_bits": cap_total,
                    "capacity_rate_bits_per_step": cap_rate,
                    "ba_gap_bits": float(ba["gap_bits"]),
                    "ba_iterations": int(ba["iterations"]),
                    "ba_converged": bool(ba["converged"]),
                    "ba_input_distribution": ba["input_distribution"],
                }
            h_out["E_probe_bits_per_step"] = min(directional_caps)
            cut_out[f"T{h}"] = h_out
        profiles[cut_name] = cut_out

    return {
        "uniform_16_state_ensemble_exact": sum(probs, F(0)) == 1 and len(starts) == 16 and len(set(probs)) == 1,
        "all_micro_intervention_budgets_valid": all_budget_ok,
        "all_channel_rows_stochastic_exact": all_rows_stochastic,
        "all_capacity_solvers_converged_within_tolerance": all_converged,
        "capacity_tolerance_bits": CAP_TOL,
        "profiles": profiles,
    }


def inert_history_joint() -> Dict[Tuple[int, int, int], Q]:
    """Joint P(T1=Y0, C1=Y1, Y2) for the S1 binary HMM.

    W0~uniform; observations and latent transitions are each correct/persistent
    with probability 3/4. No action or mortality channel exists here.
    """
    out: Dict[Tuple[int, int, int], Q] = {}
    for w0 in (0, 1):
        pw0 = F(1, 2)
        for y0 in (0, 1):
            py0 = F(3, 4) if y0 == w0 else F(1, 4)
            tape = y0
            for w1 in (0, 1):
                pw1 = F(3, 4) if w1 == w0 else F(1, 4)
                for y1 in (0, 1):
                    py1 = F(3, 4) if y1 == w1 else F(1, 4)
                    core = y1
                    for w2 in (0, 1):
                        pw2 = F(3, 4) if w2 == w1 else F(1, 4)
                        for y2 in (0, 1):
                            py2 = F(3, 4) if y2 == w2 else F(1, 4)
                            k = (tape, core, y2)
                            out[k] = out.get(k, F(0)) + pw0 * py0 * pw1 * py1 * pw2 * py2
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("history joint not normalized")
    return out


def cmi_tape_future_given_core_bits(joint: Mapping[Tuple[int, int, int], Q]) -> float:
    p_c: Dict[int, Q] = {}
    p_tc: Dict[Tuple[int, int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    for (tape, core, future), p in joint.items():
        p_c[core] = p_c.get(core, F(0)) + p
        p_tc[(tape, core)] = p_tc.get((tape, core), F(0)) + p
        p_fc[(future, core)] = p_fc.get((future, core), F(0)) + p
    total = 0.0
    for (tape, core, future), p in joint.items():
        if p == 0:
            continue
        ratio = (p * p_c[core]) / (p_tc[(tape, core)] * p_fc[(future, core)])
        total += float(p) * log2(float(ratio))
    return total


def inert_history_recurrence_channels() -> Mapping[str, object]:
    # Internal state order is (C,T). Under inert history dynamics T'=C.
    # C' is external Y' and therefore independent of do(T) in this internal probe.
    # For C->T, do(C=0/1) makes T' deterministic 0/1.
    c_to_t: Channel = ((F(1), F(0)), (F(0), F(1)))
    # For T->C use the stationary symmetric sensory marginal: both rows identical.
    t_to_c: Channel = ((F(1, 2), F(1, 2)), (F(1, 2), F(1, 2)))
    c1 = deterministic_binary_capacity_exact(c_to_t)
    c2 = deterministic_binary_capacity_exact(t_to_c)
    return {
        "C_to_T_channel": c_to_t,
        "T_to_C_channel": t_to_c,
        "C_to_T_capacity_bits_exact": c1,
        "T_to_C_capacity_bits_exact": c2,
        "E_probe_bits_exact": min(c1, c2),
    }


def run_gate_rf_h() -> GateRFHResult:
    checks: Dict[str, object] = {}

    # Gate R
    r = gate_r_channels()
    checks["gate_R"] = r
    r_pass = all([
        r["ff_C_X_to_Y_bits_exact"] == 1,
        r["ff_C_Y_to_X_bits_exact"] == 0,
        r["ff_E_probe_bits_exact"] == 0,
        r["reciprocal_C_X_to_Y_bits_exact"] == 1,
        r["reciprocal_C_Y_to_X_bits_exact"] == 1,
        r["reciprocal_E_probe_bits_exact"] == 1,
    ])

    # Gate F
    f = gate_f_profiles()
    checks["gate_F"] = f
    f_pass = all([
        bool(f["uniform_16_state_ensemble_exact"]),
        bool(f["all_micro_intervention_budgets_valid"]),
        bool(f["all_channel_rows_stochastic_exact"]),
        bool(f["all_capacity_solvers_converged_within_tolerance"]),
    ])

    # Inert history tape adversarial control
    joint = inert_history_joint()
    j = cmi_tape_future_given_core_bits(joint)
    rec = inert_history_recurrence_channels()
    history = {
        "J_tape_bits": j,
        "J_tape_positive": j > 0.0,
        "recurrence": rec,
        "E_probe_zero_exact": rec["E_probe_bits_exact"] == 0,
        "separation_predictive_but_not_reciprocal": j > 0.0 and rec["E_probe_bits_exact"] == 0,
    }
    checks["inert_history_control"] = history
    h_pass = bool(history["separation_predictive_but_not_reciprocal"])

    return GateRFHResult(r_pass, f_pass, h_pass, checks)


if __name__ == "__main__":
    r = run_gate_rf_h()
    print("Gate R:", "PASS" if r.gate_r_passed else "FAIL")
    print("Gate F:", "PASS" if r.gate_f_passed else "FAIL")
    print("Inert-history control:", "PASS" if r.history_control_passed else "FAIL")
