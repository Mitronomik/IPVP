from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations, product
from functools import lru_cache
from math import log2
from typing import Dict, Iterable, Mapping, Sequence, Tuple

from pilot0_exact import (
    BAcc,
    DAGGER,
    DAGGER_E,
    EXTERNAL_STATES,
    HORIZONS,
    T_EVAL,
    bacc_from_external,
    causal_dead_set,
    controlled_external_kernel,
    future_bacc_distribution,
    q_eval,
    row_sums,
    vec_mat,
)
from gate_x4_exact import minimal_predictive_support_family

Q = F
Z3 = Tuple[int, int, int]
IState = Tuple[Z3, int]  # (internal 3-bit state, external-state index)
Future = Tuple[BAcc, ...]

Z_STATES: Tuple[Z3, ...] = tuple(product((0, 1), repeat=3))
I_STATES: Tuple[IState, ...] = tuple((z, e) for z in Z_STATES for e in range(9))
I_INDEX = {s: i for i, s in enumerate(I_STATES)}
DEAD_I = frozenset(I_INDEX[(z, DAGGER_E)] for z in Z_STATES)
VIABILITY_HORIZONS = (1, 2, 4, 8, 16, 32)


def parity(z: Z3) -> int:
    return z[0] ^ z[1] ^ z[2]


def codewords_for_parity(h: int) -> Tuple[Z3, ...]:
    return tuple(z for z in Z_STATES if parity(z) == h)


PARITY_CODES = {h: codewords_for_parity(h) for h in (0, 1)}


def recurrent_memory_step(z: Z3, y_current: int) -> Z3:
    """Strongly-connected linear parity-memory update.

    z1' = z1 xor z2
    z2' = z2 xor z3
    z3' = z1 xor z3 xor y_t

    Therefore parity(z') = y_t exactly.  The 3x3 GF(2) map has rank 2;
    restricted to either old-parity coset it is a bijection onto the new
    parity-y_t coset, preserving a uniform two-bit mask while all three
    physical bits participate in a directed cycle z1 -> z3 -> z2 -> z1.
    """
    z1, z2, z3 = z
    out = (z1 ^ z2, z2 ^ z3, z1 ^ z3 ^ y_current)
    if parity(out) != y_current:
        raise AssertionError("recurrent parity update failed")
    return out


def passive_memory_distribution(y_current: int) -> Mapping[Z3, Q]:
    """Fresh random parity code: no dependence on current internal state."""
    return {z: F(1, 4) for z in PARITY_CODES[y_current]}


def native_p_a1(h_prev_obs: int, y_current: int) -> Q:
    """Frozen posterior-matching native policy.

    Derived from the Sandbox Q_W=Q_Y=(3/4 diagonal, 1/4 off-diagonal)
    HMM under a symmetric prior, interpreting h as Y_{t-1}.  At t=0 the
    parity is deliberately randomized, a common transient shared by both
    twins.  The policy is not claimed optimal; it is fixed only to ensure the
    predictive memory is physically read by native behavior.
    """
    table = {
        (0, 0): F(1, 6),
        (0, 1): F(9, 14),
        (1, 0): F(5, 14),
        (1, 1): F(5, 6),
    }
    return table[(h_prev_obs, y_current)]


def initial_i1() -> Tuple[Q, ...]:
    """Sandbox initialization with Z0 uniform over all 8 internal codes."""
    v = [F(0)] * len(I_STATES)
    # W0 uniform, Y0 via Q_Y, R0=2. External masses are 3/8,1/8,1/8,3/8.
    ext = {
        1: F(3, 8),  # (0,0,2)
        3: F(1, 8),  # (0,1,2)
        5: F(1, 8),  # (1,0,2)
        7: F(3, 8),  # (1,1,2)
    }
    for z in Z_STATES:
        for e, p in ext.items():
            v[I_INDEX[(z, e)]] = F(1, 8) * p
    if sum(v, F(0)) != 1:
        raise AssertionError("I1 initial distribution not normalized")
    return tuple(v)


def i1_kernel(kind: str) -> Tuple[Tuple[Q, ...], ...]:
    """Full exact 72x72 closed-loop Sandbox kernel for a controller twin.

    kind='passive': fresh random 3-bit parity encoding of current Y_t.
    kind='recurrent': deterministic strongly-connected linear update.

    Both use exactly the same native action policy, which depends only on the
    decoded parity h=Y_{t-1} and current Y_t. On physical death all internal
    dynamics are quenched to z=000; this is a frozen Pilot-I1 modelling choice
    to prevent an autonomous post-death controller clock from changing D_K.
    """
    if kind not in {"passive", "recurrent"}:
        raise ValueError("kind must be passive or recurrent")
    p0 = controlled_external_kernel(0)
    p1 = controlled_external_kernel(1)
    n = len(I_STATES)
    rows = [[F(0) for _ in range(n)] for _ in range(n)]

    for i, (z, e) in enumerate(I_STATES):
        ext = EXTERNAL_STATES[e]
        if ext == DAGGER:
            rows[i][I_INDEX[((0, 0, 0), DAGGER_E)]] = F(1)
            continue
        _w, y, _r = ext
        p_a1 = native_p_a1(parity(z), y)
        action_probs = ((0, F(1) - p_a1), (1, p_a1))
        for a, pa in action_probs:
            pe_kernel = p0 if a == 0 else p1
            for e_next, pe in enumerate(pe_kernel[e]):
                if pe == 0:
                    continue
                if e_next == DAGGER_E:
                    rows[i][I_INDEX[((0, 0, 0), DAGGER_E)]] += pa * pe
                    continue
                if kind == "passive":
                    for z_next, pz in passive_memory_distribution(y).items():
                        rows[i][I_INDEX[(z_next, e_next)]] += pa * pe * pz
                else:
                    z_next = recurrent_memory_step(z, y)
                    rows[i][I_INDEX[(z_next, e_next)]] += pa * pe

    frozen = tuple(tuple(row) for row in rows)
    if not all(s == 1 for s in row_sums(frozen)):
        raise AssertionError("I1 kernel row not stochastic")
    return frozen


def external_marginal(v: Sequence[Q]) -> Tuple[Q, ...]:
    out = [F(0)] * 9
    for p, (_z, e) in zip(v, I_STATES):
        out[e] += p
    return tuple(out)


def parity_external_marginal(v: Sequence[Q]) -> Mapping[Tuple[int, int], Q]:
    out: Dict[Tuple[int, int], Q] = {}
    for p, (z, e) in zip(v, I_STATES):
        k = (parity(z), e)
        out[k] = out.get(k, F(0)) + p
    return out


def live_occupancy_q(kernel) -> Tuple[Q, ...]:
    # The primary Sandbox ensemble conditions on operational dagger, not D_K.
    return q_eval(kernel, initial_i1(), DEAD_I, T_EVAL)


def survival_profile(kernel, dead: Iterable[int], horizons=VIABILITY_HORIZONS) -> Mapping[int, Tuple[Q, ...]]:
    """Exact V_T^nat(s) for an absorbing D_K."""
    dead = set(dead)
    n = len(kernel)
    live_indicator = tuple(F(0) if i in dead else F(1) for i in range(n))
    # row-vector semantics are inconvenient for statewise survival; iterate
    # dynamic programming backwards: v_{t+1}(s)=sum_s' K[s,s'] v_t(s').
    v = live_indicator
    out: Dict[int, Tuple[Q, ...]] = {}
    max_h = max(horizons)
    for t in range(1, max_h + 1):
        v = tuple(sum(kernel[i][j] * v[j] for j in range(n)) for i in range(n))
        if t in horizons:
            out[t] = v
    return out


def _ctx_index_values(joint_raw):
    contexts = sorted({(b, u) for (_z, b, u, _f) in joint_raw}, key=repr)
    futures = sorted({_f for (_z, _b, _u, _f) in joint_raw}, key=repr)
    return {c: i for i, c in enumerate(contexts)}, {f: i for i, f in enumerate(futures)}


def build_predictive_joint(q: Sequence[Q], h: int) -> Dict[Tuple[Z3, int, int], Q]:
    """Exact current Z / context(Bacc,U) / controlled-future joint."""
    p0 = controlled_external_kernel(0)
    p1 = controlled_external_kernel(1)
    us = tuple(product((0, 1), repeat=h))
    p_u = F(1, len(us))
    raw: Dict[Tuple[Z3, BAcc, Tuple[int, ...], Future], Q] = {}
    for mass, (z, e) in zip(q, I_STATES):
        if mass == 0 or e == DAGGER_E:
            continue
        b = bacc_from_external(e)
        for u in us:
            fd = future_bacc_distribution(e, u, p0, p1)
            for fut, pf in fd.items():
                k = (z, b, u, fut)
                raw[k] = raw.get(k, F(0)) + mass * p_u * pf
    c_idx, f_idx = _ctx_index_values(raw)
    out: Dict[Tuple[Z3, int, int], Q] = {}
    for (z, b, u, fut), p in raw.items():
        k = (z, c_idx[(b, u)], f_idx[fut])
        out[k] = out.get(k, F(0)) + p
    # q_eval is normalized over alive state person-time, and U/F preserve mass.
    if sum(out.values(), F(0)) != 1:
        raise AssertionError(f"predictive joint not normalized: {sum(out.values(), F(0))}")
    return out


def cmi_whole_z_bits(joint: Mapping[Tuple[Z3, int, int], Q]) -> float:
    p_c: Dict[int, Q] = {}
    p_zc: Dict[Tuple[Z3, int], Q] = {}
    p_fc: Dict[Tuple[int, int], Q] = {}
    total = 0.0
    for (z, c, f), p in joint.items():
        p_c[c] = p_c.get(c, F(0)) + p
        p_zc[(z, c)] = p_zc.get((z, c), F(0)) + p
        p_fc[(f, c)] = p_fc.get((f, c), F(0)) + p
    for (z, c, f), p in joint.items():
        if p == 0:
            continue
        ratio = (p * p_c[c]) / (p_zc[(z, c)] * p_fc[(f, c)])
        total += float(p) * log2(float(ratio))
    return total


def bit_target_distribution(kind: str, state: Z3, y: int, target_bit: int) -> Tuple[Q, Q]:
    probs = [F(0), F(0)]
    if kind == "passive":
        nxt = passive_memory_distribution(y)
    elif kind == "recurrent":
        nxt = {recurrent_memory_step(state, y): F(1)}
    else:
        raise ValueError(kind)
    for z_next, p in nxt.items():
        probs[z_next[target_bit]] += p
    return tuple(probs)  # type: ignore[return-value]


def exact_binary_cross_cut_probe(kind: str, source_bit: int, target_bit: int, y: int = 0) -> Mapping[str, object]:
    """Frozen binary micro-probe: overwrite one source bit 0/1 on zero background."""
    rows = []
    for u in (0, 1):
        s = [0, 0, 0]
        s[source_bit] = u
        rows.append(bit_target_distribution(kind, tuple(s), y, target_bit))
    different = rows[0] != rows[1]
    # For the preregistered recurrent witnesses the channel is noiseless binary;
    # passive rows are identical. Keep the exact row object primary.
    cap = 1.0 if rows in [[(F(1), F(0)), (F(0), F(1))], [(F(0), F(1)), (F(1), F(0))]] else 0.0 if not different else None
    return {"rows": tuple(rows), "rows_differ_exact": different, "capacity_bits_if_identity_or_constant": cap}


def recurrence_cut_profile(kind: str) -> Mapping[str, object]:
    """Three preregistered bipartitions, each with exact one-bit witnesses both ways."""
    # For cut {0}|{1,2}: 0 -> 2 and 1 -> 0.
    # For cut {1}|{0,2}: 1 -> 0 and 2 -> 1.
    # For cut {2}|{0,1}: 2 -> 1 and 0 -> 2.
    specs = {
        "z1|z2z3": ((0, 2), (1, 0)),
        "z2|z1z3": ((1, 0), (2, 1)),
        "z3|z1z2": ((2, 1), (0, 2)),
    }
    out = {}
    for cut, ((a, b), (c, d)) in specs.items():
        fwd = exact_binary_cross_cut_probe(kind, a, b)
        rev = exact_binary_cross_cut_probe(kind, c, d)
        out[cut] = {
            "forward_source_target": (a, b),
            "reverse_source_target": (c, d),
            "forward": fwd,
            "reverse": rev,
            "reciprocal_exact": bool(fwd["rows_differ_exact"] and rev["rows_differ_exact"]),
        }
    return out


@dataclass(frozen=True)
class GateI1Result:
    status: str
    checks: Mapping[str, object]


@lru_cache(maxsize=1)
def run_gate_i1() -> GateI1Result:
    kp = i1_kernel("passive")
    kr = i1_kernel("recurrent")
    rho = initial_i1()

    # Exact single-time distribution equivalence through and beyond evaluation horizon.
    vp = rho
    vr = rho
    full_state_distributions_equal = True
    external_trajectories_equal = True
    parity_external_trajectories_equal = True
    for _t in range(T_EVAL + 1):
        if vp != vr:
            full_state_distributions_equal = False
        if external_marginal(vp) != external_marginal(vr):
            external_trajectories_equal = False
        if parity_external_marginal(vp) != parity_external_marginal(vr):
            parity_external_trajectories_equal = False
        vp = vec_mat(vp, kp)
        vr = vec_mat(vr, kr)

    dk_p = causal_dead_set(kp)
    dk_r = causal_dead_set(kr)
    dk_expected = DEAD_I

    q_p = live_occupancy_q(kp)
    q_r = live_occupancy_q(kr)

    viability_p = survival_profile(kp, dk_p)
    viability_r = survival_profile(kr, dk_r)
    viability_equal = all(viability_p[t] == viability_r[t] for t in VIABILITY_HORIZONS)

    pred = {}
    pred_pass = True
    for h in HORIZONS:
        jp = build_predictive_joint(q_p, h)
        jr = build_predictive_joint(q_r, h)
        fam_p = minimal_predictive_support_family(jp, 3)
        fam_r = minimal_predictive_support_family(jr, 3)
        j_p = cmi_whole_z_bits(jp)
        j_r = cmi_whole_z_bits(jr)
        equal_joint = jp == jr
        support_expected = ((0, 1, 2),)
        h_ok = (
            equal_joint
            and fam_p["predictive_supports"] == support_expected
            and fam_r["predictive_supports"] == support_expected
            and j_p > 0.0
            and abs(j_p - j_r) <= 1e-15
        )
        pred_pass = pred_pass and h_ok
        pred[h] = {
            "predictive_joint_equal_exact": equal_joint,
            "passive_predictive_supports": fam_p["predictive_supports"],
            "recurrent_predictive_supports": fam_r["predictive_supports"],
            "J_passive_bits": j_p,
            "J_recurrent_bits": j_r,
            "expected_full_three_bit_support": support_expected,
            "pass": h_ok,
        }

    rec_p = recurrence_cut_profile("passive")
    rec_r = recurrence_cut_profile("recurrent")
    passive_all_zero = all(not x["reciprocal_exact"] for x in rec_p.values())
    recurrent_all_reciprocal = all(x["reciprocal_exact"] for x in rec_r.values())
    recurrent_all_identity_capacity_1 = all(
        x["forward"]["capacity_bits_if_identity_or_constant"] == 1.0
        and x["reverse"]["capacity_bits_if_identity_or_constant"] == 1.0
        for x in rec_r.values()
    )
    passive_all_constant_capacity_0 = all(
        x["forward"]["capacity_bits_if_identity_or_constant"] == 0.0
        and x["reverse"]["capacity_bits_if_identity_or_constant"] == 0.0
        for x in rec_p.values()
    )

    policy_read_exact = (
        native_p_a1(0, 0) != native_p_a1(1, 0)
        and native_p_a1(0, 1) != native_p_a1(1, 1)
    )

    checks = {
        "definition": {
            "status": "first integrated finite positive/negative controller pair in Sandbox-M0",
            "new_scalar": False,
            "dib_enabled": False,
            "cstar_used_as_modelness_carrier": False,
            "physical_internal_component_order": ("Z1", "Z2", "Z3"),
            "memory_code": "parity(Z)=previous accessible observation Y_{t-1} after one-step burn-in",
            "native_policy": "same fixed posterior-matching policy for both twins; reads parity(Z) and current Y",
            "death_quench": "on operational dagger, internal state resets to 000 and remains physically quenched",
        },
        "kernel_rows_stochastic_exact": {
            "passive": all(s == 1 for s in row_sums(kp)),
            "recurrent": all(s == 1 for s in row_sums(kr)),
        },
        "trajectory_equivalence": {
            "full_single_time_state_distributions_equal_t0_to_t32_exact": full_state_distributions_equal,
            "external_marginals_equal_t0_to_t32_exact": external_trajectories_equal,
            "parity_external_marginals_equal_t0_to_t32_exact": parity_external_trajectories_equal,
            "q_eval_equal_exact": q_p == q_r,
        },
        "causal_death": {
            "passive_DK_equals_all_dagger_internal_states": dk_p == dk_expected,
            "recurrent_DK_equals_all_dagger_internal_states": dk_r == dk_expected,
            "DK_equal_exact": dk_p == dk_r,
            "DK_size": len(dk_p),
        },
        "native_viability": {
            "horizons": VIABILITY_HORIZONS,
            "full_statewise_profiles_equal_exact": viability_equal,
        },
        "native_policy_physically_reads_memory_exact": policy_read_exact,
        "controlled_prediction": pred,
        "recurrence_probe": {
            "passive": rec_p,
            "recurrent": rec_r,
            "passive_all_cuts_nonreciprocal_exact": passive_all_zero,
            "passive_all_binary_probe_capacities_zero": passive_all_constant_capacity_0,
            "recurrent_all_cuts_reciprocal_exact": recurrent_all_reciprocal,
            "recurrent_all_binary_probe_capacities_one_bit": recurrent_all_identity_capacity_1,
        },
        "interpretation": (
            "The passive and recurrent twins have identical one-time physical-state distributions, "
            "external trajectories, q_eval, native viability, native policy readout, controlled predictive "
            "joints, and the same three-bit minimal predictive support. They differ only in the internal "
            "state-transition mechanism: fresh parity recoding versus a strongly-connected deterministic "
            "linear recurrence. Thus Pilot-I1 supplies the first common-Sandbox positive/negative pair with "
            "prediction and recurrence evaluated together, without introducing a new consciousness scalar."
        ),
    }

    passed = all([
        checks["kernel_rows_stochastic_exact"]["passive"],
        checks["kernel_rows_stochastic_exact"]["recurrent"],
        full_state_distributions_equal,
        external_trajectories_equal,
        parity_external_trajectories_equal,
        q_p == q_r,
        dk_p == dk_expected,
        dk_r == dk_expected,
        viability_equal,
        policy_read_exact,
        pred_pass,
        passive_all_zero,
        passive_all_constant_capacity_0,
        recurrent_all_reciprocal,
        recurrent_all_identity_capacity_1,
    ])
    return GateI1Result(status="PASS" if passed else "FAIL", checks=checks)


if __name__ == "__main__":
    r = run_gate_i1()
    print("Gate I1:", r.status)
    for h, d in r.checks["controlled_prediction"].items():
        print(f"  H={h}: J={d['J_recurrent_bits']:.15f} bits supports={d['recurrent_predictive_supports']}")
    print("  passive recurrence all cuts:", r.checks["recurrence_probe"]["passive_all_cuts_nonreciprocal_exact"])
    print("  recurrent recurrence all cuts:", r.checks["recurrence_probe"]["recurrent_all_cuts_reciprocal_exact"])
