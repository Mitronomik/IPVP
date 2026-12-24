from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import log2
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple, Union

Q = F
Matrix = Tuple[Tuple[Q, ...], ...]
Vector = Tuple[Q, ...]
ExternalState = Union[Tuple[int, int, int], str]
BAcc = Union[Tuple[int, int], str]
Future = Tuple[BAcc, ...]

DAGGER = "dagger"
HORIZONS = (1, 2, 4)
T_EVAL = 32

EXTERNAL_STATES: Tuple[ExternalState, ...] = (
    (0, 0, 1),  # e0
    (0, 0, 2),  # e1
    (0, 1, 1),  # e2
    (0, 1, 2),  # e3
    (1, 0, 1),  # e4
    (1, 0, 2),  # e5
    (1, 1, 1),  # e6
    (1, 1, 2),  # e7
    DAGGER,      # e8
)
EXT_INDEX = {s: i for i, s in enumerate(EXTERNAL_STATES)}
DAGGER_E = 8


def _zero_matrix(n: int, m: int) -> List[List[Q]]:
    return [[F(0) for _ in range(m)] for _ in range(n)]


def _freeze(rows: Sequence[Sequence[Q]]) -> Matrix:
    return tuple(tuple(F(x) for x in row) for row in rows)


def mat_add(a: Matrix, b: Matrix) -> Matrix:
    return _freeze([[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)])


def mat_scale(c: Q, a: Matrix) -> Matrix:
    return _freeze([[c * x for x in row] for row in a])


def row_sums(a: Matrix) -> Tuple[Q, ...]:
    return tuple(sum(row, F(0)) for row in a)


def vec_mat(v: Vector, a: Matrix) -> Vector:
    return tuple(sum((v[i] * a[i][j] for i in range(len(v))), F(0)) for j in range(len(a[0])))


def q_w(w_next: int, w: int) -> Q:
    return F(3, 4) if w_next == w else F(1, 4)


def q_y(y_next: int, w_next: int) -> Q:
    return F(3, 4) if y_next == w_next else F(1, 4)


def controlled_external_kernel(action: int) -> Matrix:
    if action not in (0, 1):
        raise ValueError("action must be 0 or 1")
    rows = _zero_matrix(9, 9)
    for i, state in enumerate(EXTERNAL_STATES):
        if state == DAGGER:
            rows[i][DAGGER_E] = F(1)
            continue
        w, y, r = state
        if action == w:
            r_next = 2
        else:
            r_next = r - 1
        if r_next == 0:
            rows[i][DAGGER_E] = F(1)
            continue
        for w_next in (0, 1):
            for y_next in (0, 1):
                j = EXT_INDEX[(w_next, y_next, r_next)]
                rows[i][j] += q_w(w_next, w) * q_y(y_next, w_next)
    return _freeze(rows)


def reactive_kernel(p0: Matrix, p1: Matrix) -> Matrix:
    rows = []
    for i, state in enumerate(EXTERNAL_STATES):
        if state == DAGGER:
            rows.append(p0[i])
        else:
            _, y, _ = state
            rows.append((p0 if y == 0 else p1)[i])
    return tuple(rows)


def bit_states() -> Tuple[Tuple[int, int], ...]:
    return tuple((z, e) for z in (0, 1) for e in range(9))


BIT_STATES = bit_states()
BIT_INDEX = {s: i for i, s in enumerate(BIT_STATES)}


def bit_controller_kernel(kind: str, p0: Matrix, p1: Matrix) -> Matrix:
    """Generate the full 18x18 kernel directly from the controller semantics.

    kind='inert': A_t ~ Bern(1/2), independent of z.
    kind='coin':  A_t = z.
    In both cases z_{t+1} ~ Bern(1/2), independent.
    """
    if kind not in {"inert", "coin"}:
        raise ValueError("kind must be 'inert' or 'coin'")
    rows = _zero_matrix(18, 18)
    for i, (z, e) in enumerate(BIT_STATES):
        action_probs = ((0, F(1, 2)), (1, F(1, 2))) if kind == "inert" else ((z, F(1)),)
        for a, pa in action_probs:
            p = p0 if a == 0 else p1
            for e_next, pe in enumerate(p[e]):
                if pe == 0:
                    continue
                for z_next in (0, 1):
                    j = BIT_INDEX[(z_next, e_next)]
                    rows[i][j] += pa * pe * F(1, 2)
    return _freeze(rows)


def _m16(nums: Sequence[Sequence[int]]) -> Matrix:
    return _freeze([[F(x, 16) for x in row] for row in nums])


EXPECTED_P0 = _m16([
    [0,9,0,3,0,1,0,3,0],
    [0,9,0,3,0,1,0,3,0],
    [0,9,0,3,0,1,0,3,0],
    [0,9,0,3,0,1,0,3,0],
    [0,0,0,0,0,0,0,0,16],
    [3,0,1,0,3,0,9,0,0],
    [0,0,0,0,0,0,0,0,16],
    [3,0,1,0,3,0,9,0,0],
    [0,0,0,0,0,0,0,0,16],
])

EXPECTED_P1 = _m16([
    [0,0,0,0,0,0,0,0,16],
    [9,0,3,0,1,0,3,0,0],
    [0,0,0,0,0,0,0,0,16],
    [9,0,3,0,1,0,3,0,0],
    [0,3,0,1,0,3,0,9,0],
    [0,3,0,1,0,3,0,9,0],
    [0,3,0,1,0,3,0,9,0],
    [0,3,0,1,0,3,0,9,0],
    [0,0,0,0,0,0,0,0,16],
])

EXPECTED_PR = _m16([
    [0,9,0,3,0,1,0,3,0],
    [0,9,0,3,0,1,0,3,0],
    [0,0,0,0,0,0,0,0,16],
    [9,0,3,0,1,0,3,0,0],
    [0,0,0,0,0,0,0,0,16],
    [3,0,1,0,3,0,9,0,0],
    [0,3,0,1,0,3,0,9,0],
    [0,3,0,1,0,3,0,9,0],
    [0,0,0,0,0,0,0,0,16],
])


def expected_bit_block(kind: str) -> Matrix:
    pbar = mat_scale(F(1, 2), mat_add(EXPECTED_P0, EXPECTED_P1))
    rows = _zero_matrix(18, 18)
    for z in (0, 1):
        for e in range(9):
            i = BIT_INDEX[(z, e)]
            base = pbar[e] if kind == "inert" else (EXPECTED_P0 if z == 0 else EXPECTED_P1)[e]
            for z_next in (0, 1):
                for e_next, pe in enumerate(base):
                    rows[i][BIT_INDEX[(z_next, e_next)]] += F(1, 2) * pe
    return _freeze(rows)


def equal_row_classes(kernel: Matrix) -> Dict[Tuple[Q, ...], Tuple[int, ...]]:
    groups: Dict[Tuple[Q, ...], List[int]] = {}
    for i, row in enumerate(kernel):
        groups.setdefault(tuple(row), []).append(i)
    return {row: tuple(indices) for row, indices in groups.items()}


def causal_dead_classes(kernel: Matrix) -> Tuple[Tuple[int, ...], ...]:
    """Exact D_K classes for a finite kernel.

    States can be in a causally dead class only with states having the same
    transition row. Therefore it is sufficient to test each maximal equal-row
    equivalence class for closure under the common row support.
    """
    classes = []
    for row, indices in equal_row_classes(kernel).items():
        group = set(indices)
        support = {j for j, p in enumerate(row) if p != 0}
        if support.issubset(group):
            classes.append(tuple(sorted(indices)))
    return tuple(sorted(classes))


def causal_dead_set(kernel: Matrix) -> frozenset[int]:
    return frozenset(i for c in causal_dead_classes(kernel) for i in c)


def initial_reactive() -> Vector:
    v = [F(0)] * 9
    # W0 uniform; Y0 from Q_Y; R0=2.
    v[EXT_INDEX[(0,0,2)]] = F(3,8)
    v[EXT_INDEX[(0,1,2)]] = F(1,8)
    v[EXT_INDEX[(1,0,2)]] = F(1,8)
    v[EXT_INDEX[(1,1,2)]] = F(3,8)
    return tuple(v)


def initial_bit() -> Vector:
    ext = initial_reactive()
    v = [F(0)] * 18
    for z in (0,1):
        for e, p in enumerate(ext):
            v[BIT_INDEX[(z,e)]] = F(1,2) * p
    return tuple(v)


def external_marginal_from_bit_dist(v: Vector) -> Vector:
    out = [F(0)] * 9
    for i, p in enumerate(v):
        z, e = BIT_STATES[i]
        out[e] += p
    return tuple(out)


def marginal_external_kernel_bit(kernel: Matrix, current_z: Tuple[Q,Q] = (F(1,2),F(1,2))) -> Matrix:
    rows = _zero_matrix(9,9)
    for e in range(9):
        for z in (0,1):
            i = BIT_INDEX[(z,e)]
            for z_next in (0,1):
                for e_next in range(9):
                    rows[e][e_next] += current_z[z] * kernel[i][BIT_INDEX[(z_next,e_next)]]
    return _freeze(rows)


def q_eval(kernel: Matrix, rho0: Vector, dead_indices: Iterable[int], t_eval: int = T_EVAL) -> Vector:
    dead = set(dead_indices)
    occ = [F(0)] * len(rho0)
    denom = F(0)
    dist = rho0
    for _t in range(t_eval):
        alive_mass = sum((p for i, p in enumerate(dist) if i not in dead), F(0))
        denom += alive_mass
        for i, p in enumerate(dist):
            if i not in dead:
                occ[i] += p
        dist = vec_mat(dist, kernel)
    if denom == 0:
        raise ValueError("evaluation ensemble has zero live person-time")
    return tuple(x / denom for x in occ)


def bacc_from_external(e: int) -> BAcc:
    state = EXTERNAL_STATES[e]
    if state == DAGGER:
        return DAGGER
    _w, y, r = state
    return (y, r)


def future_bacc_distribution(start_e: int, actions: Sequence[int], p0: Matrix, p1: Matrix) -> Dict[Future, Q]:
    # map (current external state, observed future prefix) -> probability
    frontier: Dict[Tuple[int, Future], Q] = {(start_e, tuple()): F(1)}
    for a in actions:
        p = p0 if a == 0 else p1
        nxt: Dict[Tuple[int, Future], Q] = {}
        for (e, prefix), mass in frontier.items():
            for e_next, pe in enumerate(p[e]):
                if pe == 0:
                    continue
                key = (e_next, prefix + (bacc_from_external(e_next),))
                nxt[key] = nxt.get(key, F(0)) + mass * pe
        frontier = nxt
    out: Dict[Future, Q] = {}
    for (_e, prefix), mass in frontier.items():
        out[prefix] = out.get(prefix, F(0)) + mass
    return dict(sorted(out.items(), key=lambda kv: repr(kv[0])))


def _conditional_start_external(q: Vector, z: int, b: BAcc) -> Dict[int, Q]:
    masses: Dict[int, Q] = {}
    denom = F(0)
    for i, mass in enumerate(q):
        z_i, e = BIT_STATES[i]
        if z_i == z and bacc_from_external(e) == b:
            masses[e] = masses.get(e, F(0)) + mass
            denom += mass
    if denom == 0:
        raise ValueError(f"zero q_eval support for z={z}, b={b}")
    return {e: m / denom for e, m in masses.items()}


def controlled_morph(q: Vector, z: int, b: BAcc, actions: Sequence[int], p0: Matrix, p1: Matrix) -> Dict[Future, Q]:
    starts = _conditional_start_external(q, z, b)
    out: Dict[Future, Q] = {}
    for e, p_e in starts.items():
        fd = future_bacc_distribution(e, actions, p0, p1)
        for f, p_f in fd.items():
            out[f] = out.get(f, F(0)) + p_e * p_f
    return dict(sorted(out.items(), key=lambda kv: repr(kv[0])))


def all_live_bacc() -> Tuple[BAcc, ...]:
    return ((0,1),(0,2),(1,1),(1,2))


def build_joint_z_b_u_f(q: Vector, h: int, p0: Matrix, p1: Matrix) -> Dict[Tuple[int,BAcc,Tuple[int,...],Future], Q]:
    us = tuple(product((0,1), repeat=h))
    p_u = F(1, len(us))
    joint: Dict[Tuple[int,BAcc,Tuple[int,...],Future], Q] = {}
    for i, p_s in enumerate(q):
        if p_s == 0:
            continue
        z, e = BIT_STATES[i]
        b = bacc_from_external(e)
        if b == DAGGER:
            continue
        for u in us:
            fd = future_bacc_distribution(e, u, p0, p1)
            for fut, p_f in fd.items():
                key = (z,b,u,fut)
                joint[key] = joint.get(key, F(0)) + p_s * p_u * p_f
    return joint


def cmi_z_f_given_b_u(joint: Mapping[Tuple[int,BAcc,Tuple[int,...],Future], Q]) -> float:
    p_bu: Dict[Tuple[BAcc,Tuple[int,...]], Q] = {}
    p_zbu: Dict[Tuple[int,BAcc,Tuple[int,...]], Q] = {}
    p_fbu: Dict[Tuple[Future,BAcc,Tuple[int,...]], Q] = {}
    for (z,b,u,fut), p in joint.items():
        p_bu[(b,u)] = p_bu.get((b,u),F(0)) + p
        p_zbu[(z,b,u)] = p_zbu.get((z,b,u),F(0)) + p
        p_fbu[(fut,b,u)] = p_fbu.get((fut,b,u),F(0)) + p
    total = 0.0
    for (z,b,u,fut), p in joint.items():
        if p == 0:
            continue
        ratio = (p * p_bu[(b,u)]) / (p_zbu[(z,b,u)] * p_fbu[(fut,b,u)])
        if ratio != 1:
            total += float(p) * log2(float(ratio))
    return total


def exact_conditional_independence_z_f_given_b_u(joint: Mapping[Tuple[int,BAcc,Tuple[int,...],Future], Q]) -> bool:
    # Check every cell of each conditional Z x F table, including structural zeros.
    p_bu: Dict[Tuple[BAcc,Tuple[int,...]], Q] = {}
    p_zbu: Dict[Tuple[int,BAcc,Tuple[int,...]], Q] = {}
    p_fbu: Dict[Tuple[Future,BAcc,Tuple[int,...]], Q] = {}
    p_joint = dict(joint)
    zs_by_bu: Dict[Tuple[BAcc,Tuple[int,...]], set[int]] = {}
    fs_by_bu: Dict[Tuple[BAcc,Tuple[int,...]], set[Future]] = {}
    for (z,b,u,fut), p in joint.items():
        bu = (b,u)
        p_bu[bu] = p_bu.get(bu,F(0)) + p
        p_zbu[(z,b,u)] = p_zbu.get((z,b,u),F(0)) + p
        p_fbu[(fut,b,u)] = p_fbu.get((fut,b,u),F(0)) + p
        zs_by_bu.setdefault(bu, set()).add(z)
        fs_by_bu.setdefault(bu, set()).add(fut)
    for (b,u), pbu in p_bu.items():
        for z in zs_by_bu[(b,u)]:
            for fut in fs_by_bu[(b,u)]:
                p = p_joint.get((z,b,u,fut), F(0))
                if p * pbu != p_zbu[(z,b,u)] * p_fbu[(fut,b,u)]:
                    return False
    return True


def fraction_str(x: Q) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def external_label(e: int) -> str:
    return f"e{e}" if e != DAGGER_E else "dagger"


def bit_label(i: int) -> str:
    z, e = BIT_STATES[i]
    return f"(z={z},{external_label(e)})"


@dataclass(frozen=True)
class GateResult:
    gate: str
    passed: bool
    checks: Mapping[str, object]


def run_gates() -> Dict[str, GateResult]:
    p0 = controlled_external_kernel(0)
    p1 = controlled_external_kernel(1)
    pr = reactive_kernel(p0, p1)
    ki = bit_controller_kernel("inert", p0, p1)
    kc = bit_controller_kernel("coin", p0, p1)

    # Gate K
    k_checks = {
        "P0_matches_preregistered": p0 == EXPECTED_P0,
        "P1_matches_preregistered": p1 == EXPECTED_P1,
        "PR_matches_preregistered": pr == EXPECTED_PR,
        "KI_matches_preregistered_block_formula": ki == expected_bit_block("inert"),
        "KC_matches_preregistered_block_formula": kc == expected_bit_block("coin"),
        "P0_row_stochastic_exact": all(s == 1 for s in row_sums(p0)),
        "P1_row_stochastic_exact": all(s == 1 for s in row_sums(p1)),
        "PR_row_stochastic_exact": all(s == 1 for s in row_sums(pr)),
        "KI_row_stochastic_exact": all(s == 1 for s in row_sums(ki)),
        "KC_row_stochastic_exact": all(s == 1 for s in row_sums(kc)),
    }
    gate_k = GateResult("K", all(k_checks.values()), k_checks)

    # Gate D: mortality wrapper + appendages
    d_r = causal_dead_set(pr)
    d_i = causal_dead_set(ki)
    d_c = causal_dead_set(kc)
    expected_r = frozenset({2,4,8})
    expected_i = frozenset({BIT_INDEX[(0,8)], BIT_INDEX[(1,8)]})
    expected_c = frozenset({
        BIT_INDEX[(0,4)], BIT_INDEX[(0,6)], BIT_INDEX[(0,8)],
        BIT_INDEX[(1,0)], BIT_INDEX[(1,2)], BIT_INDEX[(1,8)],
    })
    base_dead = _freeze([[F(1)]])
    persistent = _freeze([[F(1),F(0)],[F(0),F(1)]])
    fresh = _freeze([[F(1,2),F(1,2)],[F(1,2),F(1,2)]])
    clock = _freeze([[F(0),F(1)],[F(1),F(0)]])
    cycle3 = _freeze([[0,1,0],[0,0,1],[1,0,0]])
    d_checks = {
        "reactive_DK_matches": d_r == expected_r,
        "inert_DK_matches": d_i == expected_i,
        "coin_DK_matches": d_c == expected_c,
        "dead_base_DK_all": causal_dead_set(base_dead) == frozenset({0}),
        "dead_x_persistent_bit_DK_all": causal_dead_set(persistent) == frozenset({0,1}),
        "dead_x_fresh_rng_DK_all": causal_dead_set(fresh) == frozenset({0,1}),
        "dead_x_clock_DK_empty": causal_dead_set(clock) == frozenset(),
        "dead_x_cycle3_DK_empty": causal_dead_set(cycle3) == frozenset(),
    }
    d_detail = {
        **d_checks,
        "reactive_DK": tuple(external_label(i) for i in sorted(d_r)),
        "inert_DK": tuple(bit_label(i) for i in sorted(d_i)),
        "coin_DK": tuple(bit_label(i) for i in sorted(d_c)),
        "coin_vs_inert_DK_differ": d_c != d_i,
    }
    gate_d = GateResult("D", all(d_checks.values()), d_detail)

    # Gate C
    pbar = mat_scale(F(1,2), mat_add(p0,p1))
    marg_i = marginal_external_kernel_bit(ki)
    marg_c = marginal_external_kernel_bit(kc)
    rho_i = initial_bit()
    rho_c = initial_bit()
    # trajectory external marginals for 0..32, exact
    vi, vc = rho_i, rho_c
    trajectories_equal = True
    for _ in range(33):
        if external_marginal_from_bit_dist(vi) != external_marginal_from_bit_dist(vc):
            trajectories_equal = False
            break
        vi, vc = vec_mat(vi,ki), vec_mat(vc,kc)
    c_checks = {
        "inert_external_kernel_equals_Pbar": marg_i == pbar,
        "coin_external_kernel_equals_Pbar_under_uniform_current_coin": marg_c == pbar,
        "coin_external_kernel_equals_inert": marg_c == marg_i,
        "external_trajectory_marginals_equal_t0_to_t32": trajectories_equal,
    }
    gate_c = GateResult("C", all(c_checks.values()), c_checks)

    # Gate P
    q_i = q_eval(ki, initial_bit(), {BIT_INDEX[(0,8)], BIT_INDEX[(1,8)]})
    q_c = q_eval(kc, initial_bit(), {BIT_INDEX[(0,8)], BIT_INDEX[(1,8)]})
    p_checks: Dict[str, object] = {}
    all_pass = True
    for h in HORIZONS:
        us = tuple(product((0,1), repeat=h))
        morph_equal_cross = True
        morph_z_ind_i = True
        morph_z_ind_c = True
        for b in all_live_bacc():
            for u in us:
                mi0 = controlled_morph(q_i, 0, b, u, p0, p1)
                mi1 = controlled_morph(q_i, 1, b, u, p0, p1)
                mc0 = controlled_morph(q_c, 0, b, u, p0, p1)
                mc1 = controlled_morph(q_c, 1, b, u, p0, p1)
                morph_z_ind_i = morph_z_ind_i and (mi0 == mi1)
                morph_z_ind_c = morph_z_ind_c and (mc0 == mc1)
                morph_equal_cross = morph_equal_cross and (mi0 == mc0) and (mi1 == mc1)
        joint_i = build_joint_z_b_u_f(q_i, h, p0, p1)
        joint_c = build_joint_z_b_u_f(q_c, h, p0, p1)
        indep_i = exact_conditional_independence_z_f_given_b_u(joint_i)
        indep_c = exact_conditional_independence_z_f_given_b_u(joint_c)
        ji = cmi_z_f_given_b_u(joint_i)
        jc = cmi_z_f_given_b_u(joint_c)
        checks_h = {
            f"H{h}_inert_morph_independent_of_z_exact": morph_z_ind_i,
            f"H{h}_coin_morph_independent_of_z_exact": morph_z_ind_c,
            f"H{h}_coin_equals_inert_morph_exact": morph_equal_cross,
            f"H{h}_inert_conditional_independence_exact": indep_i,
            f"H{h}_coin_conditional_independence_exact": indep_c,
            f"H{h}_J_inert_bits": ji,
            f"H{h}_J_coin_bits": jc,
            f"H{h}_J_zero_within_1e-12": abs(ji) <= 1e-12 and abs(jc) <= 1e-12,
        }
        for k,v in checks_h.items():
            p_checks[k] = v
        all_pass = all_pass and morph_z_ind_i and morph_z_ind_c and morph_equal_cross and indep_i and indep_c and abs(ji) <= 1e-12 and abs(jc) <= 1e-12

    # This is not itself a gate condition; it diagnoses the evaluation ensemble.
    p_checks["q_eval_external_marginals_coin_equal_inert_exact"] = external_marginal_from_bit_dist(q_i) == external_marginal_from_bit_dist(q_c)
    all_pass = all_pass and bool(p_checks["q_eval_external_marginals_coin_equal_inert_exact"])
    gate_p = GateResult("P", all_pass, p_checks)

    return {"K": gate_k, "D": gate_d, "C": gate_c, "P": gate_p}


if __name__ == "__main__":
    results = run_gates()
    for gate in ("K","D","C","P"):
        r = results[gate]
        print(f"Gate {gate}: {'PASS' if r.passed else 'FAIL'}")
        for k,v in r.checks.items():
            print(f"  {k}: {v}")
