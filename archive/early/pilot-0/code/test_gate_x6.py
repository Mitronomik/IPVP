import unittest

from gate_x6_exact import run_gate_x6


class GateX6Tests(unittest.TestCase):
    def test_xor_has_zero_individual_but_one_bit_joint_information(self):
        r = run_gate_x6()
        self.assertEqual(r.status, "PASS")
        ci = r.checks["individual_exact_conditional_independence"]
        self.assertTrue(ci["X1"])
        self.assertTrue(ci["X2"])
        self.assertTrue(ci["N"])
        self.assertTrue(r.checks["joint_X1_X2_predictively_nontrivial_exact"])
        info = r.checks["diagnostic_information_bits"]
        self.assertAlmostEqual(info["I_X1_F_given_C"], 0.0, places=14)
        self.assertAlmostEqual(info["I_X2_F_given_C"], 0.0, places=14)
        self.assertAlmostEqual(info["I_X1_X2_F_given_C"], 1.0, places=14)

    def test_minimal_support_retains_joint_synergy_and_excludes_noise(self):
        r = run_gate_x6()
        self.assertEqual(r.checks["observed_predictive_supports"], ((0, 1),))
        self.assertTrue(r.checks["support_family_matches_exact"])
        self.assertTrue(r.checks["naive_marginal_filter_fails_exact"])
        self.assertEqual(r.checks["naive_individual_relevance_selector"], tuple())

    def test_same_synergistic_support_can_be_passive_or_recurrent(self):
        r = run_gate_x6()
        p = r.checks["passive_synergistic_support_recurrence_profile"][0]
        q = r.checks["recurrent_synergistic_support_recurrence_profile"][0]
        self.assertEqual(p["support"], (0, 1))
        self.assertEqual(p["direct_internal_dependency_edges"], ((0, 1),))
        self.assertFalse(p["strongly_connected_internal_dependency_graph"])
        self.assertEqual(q["direct_internal_dependency_edges"], ((0, 1), (1, 0)))
        self.assertTrue(q["strongly_connected_internal_dependency_graph"])
        self.assertTrue(r.checks["recurrence_pattern_matches_exact"])

    def test_gate_x6_passes(self):
        self.assertEqual(run_gate_x6().status, "PASS")


if __name__ == "__main__":
    unittest.main()
