from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from typing import Dict, Mapping, Sequence, Tuple

from gate_i1_exact import (
    I_INDEX,
    I_STATES,
    Z_STATES,
    build_predictive_joint,
    cmi_whole_z_bits,
    i1_kernel,
    live_occupancy_q,
    native_p_a1,
    recurrence_cut_profile,
    recurrent_memory_step,
)
from gate_x4_exact import (
    deterministic_kernel,
    direct_causal_dependency_edges,
    minimal_predictive_support_family,
    strongly_connected_support,
)
from pilot0_exact import (
    DAGGER,
    DAGGER_E,
    EXTERNAL_STATES,
    controlled_external_kernel,
    row_sums,
)

Q = F
Z3 = Tuple[int, int, int]
Mat3 = Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]

# Original I1 recurrent linear state update z' = A z xor b y over GF(2).
A_Z: Mat3 = (
    (1, 1, 0),
    (0, 1, 1),
    (1, 0, 1),
)
B_Z: Z3 = (0, 0, 1)

# Frozen invertible coordinate change q = T z.
# q0 = z0 xor z1 xor z2 is exactly the I1 predictive parity bit.
# q1 = z0, q2 = z1.
T: Mat3 = (
    (1, 1, 1),
    (1, 0, 0),
    (0, 1, 0),
)
T_INV: Mat3 = (
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 1),
)

# A_Q = T A_Z T^{-1}; B_Q = T B_Z.
A_Q: Mat3 = (
    (0, 0, 0),
    (0, 1, 1),
    (1, 1, 0),
)
B_Q: Z3 = (1, 0, 0)

HORIZONS_F2 = (1, 2, 4)


def gf2_mv(m: Mat3, v: Z3) -> Z3:
    return tuple(sum(m[i][j] * v[j] for j in range(3)) % 2 for i in range(3))  # type: ignore[return-value]


def gf2_mm(a: Mat3, b: Mat3) -> Mat3:
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(3)) % 2 for j in range(3))
        for i in range(3)
    )  # type: ignore[return-value]


def transform_z(z: Z3) -> Z3:
    return gf2_mv(T, z)


def inverse_transform_q(q: Z3) -> Z3:
    return gf2_mv(T_INV, q)


def transformed_memory_step(q: Z3, y_current: int) -> Z3:
    aq = gf2_mv(A_Q, q)
    return tuple(aq[i] ^ (B_Q[i] * y_current) for i in range(3))  # type: ignore[return-value]


def transformed_i1_kernel() -> Tuple[Tuple[Q, ...], ...]:
    """Independent construction of the I1 recurrent twin in q coordinates."""
    p0 = controlled_external_kernel(0)
    p1 = controlled_external_kernel(1)
    n = len(I_STATES)
    rows = [[F(0) for _ in range(n)] for _ in range(n)]

    for i, (q, e) in enumerate(I_STATES):
        ext = EXTERNAL_STATES[e]
        if ext == DAGGER:
            rows[i][I_INDEX[((0, 0, 0), DAGGER_E)]] = F(1)
            continue
        _w, y, _r = ext
        # q0 is parity(z), so this is exactly the original native policy.
        p_a1 = native_p_a1(q[0], y)
        for a, pa in ((0, F(1) - p_a1), (1, p_a1)):
            pe_kernel = p0 if a == 0 else p1
            for e_next, pe in enumerate(pe_kernel[e]):
                if pe == 0:
                    continue
                if e_next == DAGGER_E:
                    rows[i][I_INDEX[((0, 0, 0), DAGGER_E)]] += pa * pe
                else:
                    q_next = transformed_memory_step(q, y)
                    rows[i][I_INDEX[(q_next, e_next)]] += pa * pe

    frozen = tuple(tuple(row) for row in rows)
    if not all(s == 1 for s in row_sums(frozen)):
        raise AssertionError("transformed I1 kernel row not stochastic")
    return frozen


def kernels_are_similarity_isomorphic_exact() -> bool:
    kz = i1_kernel("recurrent")
    kq = transformed_i1_kernel()
    for z in Z_STATES:
        q = transform_z(z)
        for e in range(9):
            i_z = I_INDEX[(z, e)]
            i_q = I_INDEX[(q, e)]
            for z2 in Z_STATES:
                q2 = transform_z(z2)
                for e2 in range(9):
                    j_z = I_INDEX[(z2, e2)]
                    j_q = I_INDEX[(q2, e2)]
                    if kz[i_z][j_z] != kq[i_q][j_q]:
                        return False
    return True


def transform_predictive_joint(joint: Mapping[Tuple[Z3, int, int], Q]) -> Dict[Tuple[Z3, int, int], Q]:
    out: Dict[Tuple[Z3, int, int], Q] = {}
    for (z, c, f), p in joint.items():
        key = (transform_z(z), c, f)
        out[key] = out.get(key, F(0)) + p
    if sum(out.values(), F(0)) != 1:
        raise AssertionError("transformed predictive joint not normalized")
    return out


def transformed_cut_q0_vs_rest() -> Mapping[str, object]:
    """Exact one-step local-bit probe on q0 | {q1,q2}, with y=0.

    Forward q0->q2 is an identity binary channel on zero background.
    Reverse q1/q2->q0 is constant because q0'=y and has no old-state input.
    """
    def target(bit_source: int, bit_target: int, u: int) -> int:
        q = [0, 0, 0]
        q[bit_source] = u
        return transformed_memory_step(tuple(q), 0)[bit_target]

    forward_rows = tuple((1, 0) if target(0, 2, u) == 0 else (0, 1) for u in (0, 1))
    # Use q1 as a representative reverse source; q2 is also incapable of changing q0'.
    reverse_rows = tuple((1, 0) if target(1, 0, u) == 0 else (0, 1) for u in (0, 1))
    return {
        "cut": "q0|q1q2",
        "forward_source_target": (0, 2),
        "reverse_source_target": (1, 0),
        "forward_rows": forward_rows,
        "reverse_rows": reverse_rows,
        "forward_nonzero_exact": forward_rows[0] != forward_rows[1],
        "reverse_nonzero_exact": reverse_rows[0] != reverse_rows[1],
        "reciprocal_exact": (forward_rows[0] != forward_rows[1]) and (reverse_rows[0] != reverse_rows[1]),
        "E_binary_probe_bits": 0.0,
    }


@dataclass(frozen=True)
class GateF2Result:
    status: str
    checks: Mapping[str, object]


@lru_cache(maxsize=1)
def run_gate_f2() -> GateF2Result:
    ident = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    algebra_ok = (
        gf2_mm(T, T_INV) == ident
        and gf2_mm(T_INV, T) == ident
        and gf2_mm(gf2_mm(T, A_Z), T_INV) == A_Q
        and gf2_mv(T, B_Z) == B_Q
    )

    conjugacy_all_states = all(
        transform_z(recurrent_memory_step(z, y)) == transformed_memory_step(transform_z(z), y)
        for z in Z_STATES
        for y in (0, 1)
    )
    q0_is_predictive_parity = all(transform_z(z)[0] == (z[0] ^ z[1] ^ z[2]) for z in Z_STATES)
    policy_equivalence = all(
        native_p_a1(z[0] ^ z[1] ^ z[2], y) == native_p_a1(transform_z(z)[0], y)
        for z in Z_STATES
        for y in (0, 1)
    )
    kernel_iso = kernels_are_similarity_isomorphic_exact()

    kz = i1_kernel("recurrent")
    qz = live_occupancy_q(kz)
    predictive = {}
    all_support_switch = True
    all_joint_bijection = True
    for h in HORIZONS_F2:
        jz = build_predictive_joint(qz, h)
        jq = transform_predictive_joint(jz)
        sz = minimal_predictive_support_family(jz, 3)
        sq = minimal_predictive_support_family(jq, 3)
        support_switch = sz["predictive_supports"] == ((0, 1, 2),) and sq["predictive_supports"] == ((0,),)
        all_support_switch = all_support_switch and support_switch
        # An invertible state relabeling leaves whole-state conditional MI invariant.
        j_z_bits = cmi_whole_z_bits(jz)
        j_q_bits = cmi_whole_z_bits(jq)
        mi_same = abs(j_z_bits - j_q_bits) < 1e-14
        all_joint_bijection = all_joint_bijection and mi_same
        predictive[str(h)] = {
            "original_predictive_supports": sz["predictive_supports"],
            "transformed_predictive_supports": sq["predictive_supports"],
            "whole_state_J_original_bits": j_z_bits,
            "whole_state_J_transformed_bits": j_q_bits,
            "whole_state_J_equal_numeric": mi_same,
            "support_switch_exact": support_switch,
        }

    ko = deterministic_kernel(lambda z: recurrent_memory_step(z, 0))
    kq_internal = deterministic_kernel(lambda q: transformed_memory_step(q, 0))
    original_edges = direct_causal_dependency_edges(3, ko, (0, 1, 2))
    transformed_edges = direct_causal_dependency_edges(3, kq_internal, (0, 1, 2))
    original_strong = strongly_connected_support((0, 1, 2), original_edges)
    transformed_full_strong = strongly_connected_support((0, 1, 2), transformed_edges)
    transformed_pred_support_edges = direct_causal_dependency_edges(3, kq_internal, (0,))
    transformed_pred_support_strong = strongly_connected_support((0,), transformed_pred_support_edges)
    original_probe = recurrence_cut_profile("recurrent")
    original_all_cuts_recip = all(v["reciprocal_exact"] for v in original_probe.values())
    transformed_separating_cut = transformed_cut_q0_vs_rest()

    exposed = bool(
        algebra_ok
        and conjugacy_all_states
        and q0_is_predictive_parity
        and policy_equivalence
        and kernel_iso
        and all_support_switch
        and all_joint_bijection
        and original_strong
        and original_all_cuts_recip
        and not transformed_full_strong
        and not transformed_pred_support_strong
        and not transformed_separating_cut["reciprocal_exact"]
    )

    return GateF2Result(
        status="EXPOSED" if exposed else "FAIL_TO_EXPOSE",
        checks={
            "transform": {
                "T": T,
                "T_inv": T_INV,
                "A_original": A_Z,
                "b_original": B_Z,
                "A_transformed": A_Q,
                "b_transformed": B_Q,
                "invertible_and_similarity_algebra_exact": algebra_ok,
                "step_conjugacy_all_16_state_input_cases_exact": conjugacy_all_states,
                "q0_equals_original_predictive_parity_exact": q0_is_predictive_parity,
                "native_policy_preserved_exact": policy_equivalence,
                "full_72_state_closed_loop_kernels_isomorphic_exact": kernel_iso,
            },
            "predictive_profiles": predictive,
            "recurrence_factorization_dependence": {
                "original_dependency_edges": original_edges,
                "original_full_support_strongly_connected": original_strong,
                "original_I1_all_preregistered_cuts_reciprocal_exact": original_all_cuts_recip,
                "transformed_dependency_edges": transformed_edges,
                "transformed_full_block_strongly_connected": transformed_full_strong,
                "transformed_predictive_support": (0,),
                "transformed_predictive_support_edges": transformed_pred_support_edges,
                "transformed_predictive_support_strongly_connected": transformed_pred_support_strong,
                "transformed_q0_vs_rest_probe": transformed_separating_cut,
            },
            "interpretation": {
                "I1_positive_integration_verdict_coordinate_dependent": exposed,
                "does_not_refute_fixed_physical_factorization": True,
                "does_refute_using_abstract_state_bits_as_unanchored_physical_components": exposed,
                "anchor_problem_localized": "physical factorization + local intervention semantics",
                "new_scalar_added": False,
                "I1_status_after_F2": "implementation positive control only; not evidence of factorization-robust integrated predictive recurrence" if exposed else "unchanged",
            },
        },
    )


if __name__ == "__main__":
    r = run_gate_f2()
    print("Gate F2:", r.status)
    print("  original supports:", r.checks["predictive_profiles"]["1"]["original_predictive_supports"])
    print("  transformed supports:", r.checks["predictive_profiles"]["1"]["transformed_predictive_supports"])
    print("  original full support strong:", r.checks["recurrence_factorization_dependence"]["original_full_support_strongly_connected"])
    print("  transformed full block strong:", r.checks["recurrence_factorization_dependence"]["transformed_full_block_strongly_connected"])
    print("  transformed q0|rest reciprocal:", r.checks["recurrence_factorization_dependence"]["transformed_q0_vs_rest_probe"]["reciprocal_exact"])
