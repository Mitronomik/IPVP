import unittest
from fractions import Fraction as F

from gate_x4_exact import run_gate_x4, support_recurrence_profile
from gate_x3_exact import weak_bridge_kernel


class GateX4Tests(unittest.TestCase):
    def test_gate_x4_preregistered_pattern(self):
        r = run_gate_x4()
        self.assertEqual(r.status, "PASS")
        self.assertTrue(r.checks["pattern_matches_preregistration"])

    def test_weak_bridge_predictive_support_excludes_lfsr(self):
        r = run_gate_x4()
        weak = r.checks["weak_bridge_frankenstein"]
        self.assertEqual(weak["predictive_support_family"]["predictive_supports"], ((0, 1),))
        p = weak["support_internal_dependency_profiles"][0]
        self.assertEqual(p["direct_internal_dependency_edges"], ((0, 1),))
        self.assertFalse(p["strongly_connected_internal_dependency_graph"])

    def test_integrated_predictive_support_is_recurrently_connected(self):
        r = run_gate_x4()
        integrated = r.checks["integrated_recurrent_predictor"]
        self.assertEqual(integrated["predictive_support_family"]["predictive_supports"], ((0, 1),))
        p = integrated["support_internal_dependency_profiles"][0]
        self.assertEqual(p["direct_internal_dependency_edges"], ((0, 1), (1, 0)))
        self.assertTrue(p["strongly_connected_internal_dependency_graph"])

    def test_no_threshold_weak_bridge_family_does_not_bind_predictive_support(self):
        for eps in (F(0), F(1, 256), F(1, 64), F(1, 16), F(1, 4)):
            p = support_recurrence_profile(
                6,
                lambda s, e=eps: weak_bridge_kernel(tuple(s), e),
                ((0, 1),),
            )[0]
            self.assertEqual(p["direct_internal_dependency_edges"], ((0, 1),))
            self.assertFalse(p["strongly_connected_internal_dependency_graph"])


if __name__ == "__main__":
    unittest.main()
