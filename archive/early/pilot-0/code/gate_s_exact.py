from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from typing import Dict, Mapping, Sequence, Tuple

from pilot0_exact import (
    Q, Matrix, Vector, BAcc, Future,
    DAGGER, DAGGER_E, EXTERNAL_STATES, BIT_STATES, BIT_INDEX,
    HORIZONS, controlled_external_kernel, initial_reactive, vec_mat,
    q_eval, bacc_from_external, future_bacc_distribution,
    all_live_bacc, cmi_z_f_given_b_u,
    exact_conditional_independence_z_f_given_b_u,
)


@dataclass(frozen=True)
class GateSResult:
    status: str
    checks: Mapping[str, object]


def memory_bit_kernel(p0: Matrix, p1: Matrix) -> Matrix:
    """18x18 exact kernel for the Gate-S memory controller.

    Semantics on live states:
      Z_t is a one-bit memory of the previous accessible observation.
      Native policy is reactive: A_t = Y_t (so Z does not drive action).
      Update is Z_{t+1} = Y_t.

    At dagger, Z persists and dagger remains absorbing.
    """
    rows = [[F(0) for _ in range(18)] for _ in range(18)]
    for i, (z, e) in enumerate(BIT_STATES):
        state = EXTERNAL_STATES[e]
        if state == DAGGER:
            rows[i][BIT_INDEX[(z, DAGGER_E)]] = F(1)
            continue
        _w, y, _r = state
        p = p0 if y == 0 else p1
        z_next = y
        for e_next, pe in enumerate(p[e]):
            if pe:
                rows[i][BIT_INDEX[(z_next, e_next)]] += pe
    return tuple(tuple(row) for row in rows)


def initial_memory_bit() -> Vector:
    """Preregistered bootstrapping for Gate-S toy: Z_0 := Y_0."""
    ext = initial_reactive()
    v = [F(0)] * 18
    for e, p in enumerate(ext):
        if p == 0:
            continue
        state = EXTERNAL_STATES[e]
        if state == DAGGER:
            continue
        _w, y, _r = state
        v[BIT_INDEX[(y, e)]] = p
    return tuple(v)


def build_joint_memory_z_b_u_f(q: Vector, h: int, p0: Matrix, p1: Matrix):
    """Joint law under U~Uniform({0,1}^H), U independent, then do(A-sequence=U)."""
    us = tuple(product((0, 1), repeat=h))
    p_u = F(1, len(us))
    joint: Dict[Tuple[int, BAcc, Tuple[int, ...], Future], Q] = {}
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
                key = (z, b, u, fut)
                joint[key] = joint.get(key, F(0)) + p_s * p_u * p_f
    return joint


def conditional_start_external_memory(q: Vector, z: int, b: BAcc) -> Dict[int, Q]:
    masses: Dict[int, Q] = {}
    denom = F(0)
    for i, mass in enumerate(q):
        z_i, e = BIT_STATES[i]
        if z_i == z and bacc_from_external(e) == b:
            masses[e] = masses.get(e, F(0)) + mass
            denom += mass
    if denom == 0:
        return {}
    return {e: m / denom for e, m in masses.items()}


def controlled_morph_memory(q: Vector, z: int, b: BAcc, actions: Sequence[int], p0: Matrix, p1: Matrix) -> Dict[Future, Q]:
    starts = conditional_start_external_memory(q, z, b)
    if not starts:
        return {}
    out: Dict[Future, Q] = {}
    for e, p_e in starts.items():
        fd = future_bacc_distribution(e, actions, p0, p1)
        for fut, p_f in fd.items():
            out[fut] = out.get(fut, F(0)) + p_e * p_f
    return dict(sorted(out.items(), key=lambda kv: repr(kv[0])))


def exact_dependence_witness(joint):
    """Return one exact cross-product witness against Z ⟂ F | B,U, if any."""
    p_bu: Dict[Tuple[BAcc, Tuple[int, ...]], Q] = {}
    p_zbu: Dict[Tuple[int, BAcc, Tuple[int, ...]], Q] = {}
    p_fbu: Dict[Tuple[Future, BAcc, Tuple[int, ...]], Q] = {}
    zs_by_bu: Dict[Tuple[BAcc, Tuple[int, ...]], set[int]] = {}
    fs_by_bu: Dict[Tuple[BAcc, Tuple[int, ...]], set[Future]] = {}
    for (z, b, u, fut), p in joint.items():
        bu = (b, u)
        p_bu[bu] = p_bu.get(bu, F(0)) + p
        p_zbu[(z, b, u)] = p_zbu.get((z, b, u), F(0)) + p
        p_fbu[(fut, b, u)] = p_fbu.get((fut, b, u), F(0)) + p
        zs_by_bu.setdefault(bu, set()).add(z)
        fs_by_bu.setdefault(bu, set()).add(fut)
    for (b, u), pbu in p_bu.items():
        for z in sorted(zs_by_bu[(b, u)]):
            for fut in sorted(fs_by_bu[(b, u)], key=repr):
                p = joint.get((z, b, u, fut), F(0))
                lhs = p * pbu
                rhs = p_zbu[(z, b, u)] * p_fbu[(fut, b, u)]
                if lhs != rhs:
                    return {
                        "z": z,
                        "b": b,
                        "u": u,
                        "future": fut,
                        "lhs_joint_times_bu": lhs,
                        "rhs_marginal_product": rhs,
                        "difference": lhs - rhs,
                    }
    return None


def minimal_hmm_counterexample() -> Mapping[str, object]:
    """Exact 2-observation HMM counterexample, no mortality/actions needed.

    W0 uniform; Y0 noisy 3/4; W1 persists with 3/4; Y1 noisy 3/4.
    Z1 := Y0. We compare P(Y2 | Y1, Z1) after one more latent/observation step.

    This demonstrates that accessible Y1 is not predictive-sufficient and the
    memory bit Z1 carries extra predictive information about a future accessible
    observation despite full W1 rendering Z1 redundant.
    """
    # joint (z=Y0, w1, y1, y2)
    joint: Dict[Tuple[int, int, int, int], Q] = {}
    for w0 in (0, 1):
        pw0 = F(1, 2)
        for y0 in (0, 1):
            py0 = F(3, 4) if y0 == w0 else F(1, 4)
            z = y0
            for w1 in (0, 1):
                pw1 = F(3, 4) if w1 == w0 else F(1, 4)
                for y1 in (0, 1):
                    py1 = F(3, 4) if y1 == w1 else F(1, 4)
                    for w2 in (0, 1):
                        pw2 = F(3, 4) if w2 == w1 else F(1, 4)
                        for y2 in (0, 1):
                            py2 = F(3, 4) if y2 == w2 else F(1, 4)
                            key = (z, w1, y1, y2)
                            joint[key] = joint.get(key, F(0)) + pw0 * py0 * pw1 * py1 * pw2 * py2

    def cond_y2_given_y1_z(y1, z):
        num = {0: F(0), 1: F(0)}
        den = F(0)
        for (zz, _w1, yy1, y2), p in joint.items():
            if zz == z and yy1 == y1:
                num[y2] += p
                den += p
        return tuple(num[y] / den for y in (0, 1))

    # Omniscient conditioning: P(Y2 | W1, Y1, Z) should not depend on Z.
    def cond_y2_given_w1_y1_z(w1, y1, z):
        num = {0: F(0), 1: F(0)}
        den = F(0)
        for (zz, ww1, yy1, y2), p in joint.items():
            if zz == z and ww1 == w1 and yy1 == y1:
                num[y2] += p
                den += p
        if den == 0:
            return None
        return tuple(num[y] / den for y in (0, 1))

    interface_diff = cond_y2_given_y1_z(0, 0) != cond_y2_given_y1_z(0, 1)
    omniscient_equal = True
    omniscient_pairs = {}
    for w1 in (0, 1):
        for y1 in (0, 1):
            c0 = cond_y2_given_w1_y1_z(w1, y1, 0)
            c1 = cond_y2_given_w1_y1_z(w1, y1, 1)
            if c0 is not None and c1 is not None:
                omniscient_pairs[(w1, y1)] = (c0, c1)
                omniscient_equal = omniscient_equal and (c0 == c1)

    return {
        "P_Y2_given_Y1_0_Z0": cond_y2_given_y1_z(0, 0),
        "P_Y2_given_Y1_0_Z1": cond_y2_given_y1_z(0, 1),
        "interface_memory_changes_prediction_exact": interface_diff,
        "omniscient_conditioning_removes_memory_effect_exact": omniscient_equal,
        "omniscient_pairs": omniscient_pairs,
    }


def run_gate_s() -> GateSResult:
    p0 = controlled_external_kernel(0)
    p1 = controlled_external_kernel(1)
    km = memory_bit_kernel(p0, p1)
    rho = initial_memory_bit()
    operational_dead = {BIT_INDEX[(0, DAGGER_E)], BIT_INDEX[(1, DAGGER_E)]}
    q = q_eval(km, rho, operational_dead)

    checks: Dict[str, object] = {}
    checks["memory_kernel_rows_stochastic_exact"] = all(sum(row, F(0)) == 1 for row in km)
    checks["q_eval_sums_to_one_exact"] = sum(q, F(0)) == 1

    hmm = minimal_hmm_counterexample()
    checks["minimal_interface_memory_changes_prediction_exact"] = hmm["interface_memory_changes_prediction_exact"]
    checks["minimal_omniscient_conditioning_removes_memory_effect_exact"] = hmm["omniscient_conditioning_removes_memory_effect_exact"]
    checks["minimal_P_Y2_given_Y1_0_Z0"] = hmm["P_Y2_given_Y1_0_Z0"]
    checks["minimal_P_Y2_given_Y1_0_Z1"] = hmm["P_Y2_given_Y1_0_Z1"]

    all_h_positive = True
    all_h_exact_dep = True
    any_exact_morph_difference = False
    for h in HORIZONS:
        joint = build_joint_memory_z_b_u_f(q, h, p0, p1)
        indep = exact_conditional_independence_z_f_given_b_u(joint)
        j = cmi_z_f_given_b_u(joint)
        witness = exact_dependence_witness(joint)
        checks[f"H{h}_conditional_independence_exact"] = indep
        checks[f"H{h}_exact_dependence_witness_exists"] = witness is not None
        checks[f"H{h}_J_bits"] = j
        checks[f"H{h}_J_positive"] = j > 1e-12
        if witness is not None:
            checks[f"H{h}_witness"] = witness
        all_h_positive = all_h_positive and (j > 1e-12)
        all_h_exact_dep = all_h_exact_dep and (not indep) and (witness is not None)

        # Explicitly find at least one supported (b,u) with morph(z=0) != morph(z=1).
        morph_diff_h = False
        for b in all_live_bacc():
            for u in product((0, 1), repeat=h):
                m0 = controlled_morph_memory(q, 0, b, u, p0, p1)
                m1 = controlled_morph_memory(q, 1, b, u, p0, p1)
                if m0 and m1 and m0 != m1:
                    morph_diff_h = True
                    if f"H{h}_morph_difference_example" not in checks:
                        checks[f"H{h}_morph_difference_example"] = {
                            "b": b,
                            "u": u,
                            "z0": m0,
                            "z1": m1,
                        }
                    break
            if morph_diff_h:
                break
        checks[f"H{h}_morph_diff_exact"] = morph_diff_h
        any_exact_morph_difference = any_exact_morph_difference or morph_diff_h

    checks["all_H_J_positive"] = all_h_positive
    checks["all_H_exact_conditional_dependence"] = all_h_exact_dep
    checks["at_least_one_exact_controlled_morph_difference"] = any_exact_morph_difference

    # Gate-S is procedurally resolved if the no-go is demonstrated and the
    # agent-relative controlled predictive experiment is mathematically coherent
    # and positive on the memory toy. This does NOT validate it as the final
    # modelness coordinate or authorize DIB before prior-art audit.
    passed = all([
        bool(checks["memory_kernel_rows_stochastic_exact"]),
        bool(checks["q_eval_sums_to_one_exact"]),
        bool(checks["minimal_interface_memory_changes_prediction_exact"]),
        bool(checks["minimal_omniscient_conditioning_removes_memory_effect_exact"]),
        all_h_positive,
        all_h_exact_dep,
        any_exact_morph_difference,
    ])
    status = "RESOLVED_CANDIDATE_SURVIVES_TOY" if passed else "FAIL"
    return GateSResult(status, checks)


if __name__ == "__main__":
    r = run_gate_s()
    print(f"Gate S: {r.status}")
    for k, v in r.checks.items():
        print(f"  {k}: {v}")

# --- Supplemental robustness diagnostic: future sensory stream only ---
def sensory_future(fut: Future):
    out = []
    for b in fut:
        if b == DAGGER:
            out.append(DAGGER)
        else:
            y, _r = b
            out.append(y)
    return tuple(out)


def collapse_joint_to_sensory_future(joint):
    out = {}
    for (z,b,u,fut), p in joint.items():
        key = (z,b,u,sensory_future(fut))
        out[key] = out.get(key, F(0)) + p
    return out
