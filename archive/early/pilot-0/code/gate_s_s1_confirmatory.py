from __future__ import annotations

from fractions import Fraction as F
from math import log2
from typing import Dict, Tuple

Q = F


def q_transition(w_next: int, w: int) -> Q:
    return F(3, 4) if w_next == w else F(1, 4)


def q_obs(y: int, w: int) -> Q:
    return F(3, 4) if y == w else F(1, 4)


def joint_z_w1_y1_y2() -> Dict[Tuple[int, int, int, int], Q]:
    # W0 ~ Bern(1/2); Y0 emitted; Z1 := Y0; then W1,Y1,W2,Y2.
    out: Dict[Tuple[int, int, int, int], Q] = {}
    for w0 in (0, 1):
        for y0 in (0, 1):
            z = y0
            p0 = F(1, 2) * q_obs(y0, w0)
            for w1 in (0, 1):
                p1 = p0 * q_transition(w1, w0)
                for y1 in (0, 1):
                    p2 = p1 * q_obs(y1, w1)
                    for w2 in (0, 1):
                        p3 = p2 * q_transition(w2, w1)
                        for y2 in (0, 1):
                            key = (z, w1, y1, y2)
                            out[key] = out.get(key, F(0)) + p3 * q_obs(y2, w2)
    assert sum(out.values(), F(0)) == 1
    return out


def posterior_w1(joint, y1: int, z: int):
    nums = [F(0), F(0)]
    den = F(0)
    for (zz, w1, yy1, _y2), p in joint.items():
        if zz == z and yy1 == y1:
            nums[w1] += p
            den += p
    return tuple(x / den for x in nums)


def pred_y2(joint, y1: int, z: int):
    nums = [F(0), F(0)]
    den = F(0)
    for (zz, _w1, yy1, y2), p in joint.items():
        if zz == z and yy1 == y1:
            nums[y2] += p
            den += p
    return tuple(x / den for x in nums)


def pred_y2_omniscient(joint, w1: int, y1: int, z: int):
    nums = [F(0), F(0)]
    den = F(0)
    for (zz, ww1, yy1, y2), p in joint.items():
        if zz == z and ww1 == w1 and yy1 == y1:
            nums[y2] += p
            den += p
    return tuple(x / den for x in nums)


def cmi_z_y2_given_y1(joint) -> float:
    # Collapse W1 then compute I(Z;Y2 | Y1).
    p = {}
    for (z, _w1, y1, y2), mass in joint.items():
        p[(z, y1, y2)] = p.get((z, y1, y2), F(0)) + mass
    py = {}; pzy = {}; py2y = {}
    for (z, y1, y2), mass in p.items():
        py[y1] = py.get(y1, F(0)) + mass
        pzy[(z, y1)] = pzy.get((z, y1), F(0)) + mass
        py2y[(y2, y1)] = py2y.get((y2, y1), F(0)) + mass
    total = 0.0
    for (z, y1, y2), mass in p.items():
        ratio = (mass * py[y1]) / (pzy[(z, y1)] * py2y[(y2, y1)])
        total += float(mass) * log2(float(ratio))
    return total


def run_s1():
    j = joint_z_w1_y1_y2()
    post00 = posterior_w1(j, 0, 0)
    post01 = posterior_w1(j, 0, 1)
    pred00 = pred_y2(j, 0, 0)
    pred01 = pred_y2(j, 0, 1)

    omniscient_equal = True
    omniscient = {}
    for w1 in (0, 1):
        for y1 in (0, 1):
            a = pred_y2_omniscient(j, w1, y1, 0)
            b = pred_y2_omniscient(j, w1, y1, 1)
            omniscient[(w1, y1)] = (a, b)
            omniscient_equal = omniscient_equal and (a == b)

    checks = {
        "posterior_W1_given_Y1_0_Z0": post00,
        "posterior_W1_given_Y1_0_Z1": post01,
        "posterior_expected_Z0_exact": post00 == (F(5, 6), F(1, 6)),
        "posterior_expected_Z1_exact": post01 == (F(9, 14), F(5, 14)),
        "prediction_Y2_given_Y1_0_Z0": pred00,
        "prediction_Y2_given_Y1_0_Z1": pred01,
        "prediction_expected_Z0_exact": pred00 == (F(7, 12), F(5, 12)),
        "prediction_expected_Z1_exact": pred01 == (F(15, 28), F(13, 28)),
        "interface_prediction_diff_exact": pred00 != pred01,
        "omniscient_prediction_equal_across_Z_exact": omniscient_equal,
        "omniscient_predictions": omniscient,
        "J_bits_I_Z1_Y2_given_Y1": cmi_z_y2_given_y1(j),
    }
    passed = all([
        checks["posterior_expected_Z0_exact"],
        checks["posterior_expected_Z1_exact"],
        checks["prediction_expected_Z0_exact"],
        checks["prediction_expected_Z1_exact"],
        checks["interface_prediction_diff_exact"],
        checks["omniscient_prediction_equal_across_Z_exact"],
        checks["J_bits_I_Z1_Y2_given_Y1"] > 0,
    ])
    return passed, checks


if __name__ == "__main__":
    passed, checks = run_s1()
    print("Gate S confirmatory S1:", "PASS" if passed else "FAIL")
    for k, v in checks.items():
        print(f"  {k}: {v}")
