import unittest

from gate_f3_exact import (
    COARSE_CUT,
    EXPECTED_HIDDEN_SINK_BAD_CUTS,
    run_gate_f3,
)


class GateF3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run_gate_f3()

    def test_robust_ring_survives_both_physical_granularities(self):
        x = self.r.checks["robust_ring_control"]
        self.assertTrue(x["fine_verdict"])
        self.assertTrue(x["paired_verdict"])
        self.assertTrue(x["shared_coarse_cut_channels_equal_exact"])
        self.assertEqual(x["fine"]["nonreciprocal_cuts"], ())

    def test_hidden_sink_system_flips_qualitative_verdict(self):
        x = self.r.checks["hidden_sink_adversarial_system"]
        self.assertFalse(x["fine_verdict"])
        self.assertTrue(x["paired_verdict"])
        self.assertTrue(x["qualitative_verdict_flips_with_physical_granularity"])
        self.assertEqual(x["fine"]["nonreciprocal_cuts"], EXPECTED_HIDDEN_SINK_BAD_CUTS)
        self.assertTrue(x["fine_nonreciprocal_cuts_match_preregistration_exact"])

    def test_same_micro_intervention_budget_and_shared_cut_are_preserved(self):
        for name in ("robust_ring_control", "hidden_sink_adversarial_system"):
            x = self.r.checks[name]
            self.assertTrue(x["fine"]["all_same_single_microbit_budget"])
            self.assertTrue(x["paired"]["all_same_single_microbit_budget"])
            self.assertTrue(x["shared_coarse_cut_channels_equal_exact"])
            self.assertIn(repr(COARSE_CUT), x["fine"]["profiles"])
            self.assertIn(repr(COARSE_CUT), x["paired"]["profiles"])

    def test_interpretation_does_not_claim_anchor_solution(self):
        x = self.r.checks["interpretation"]
        self.assertTrue(x["physical_interventions_held_fixed"])
        self.assertTrue(x["coarse_grouping_can_hide_internal_one_way_appendages"])
        self.assertTrue(x["factorization_problem_remains"])
        self.assertTrue(x["fundamental_recurrence_coordinate_not_validated"])
        self.assertTrue(x["does_not_select_an_optimal_granularity"])
        self.assertTrue(x["does_not_add_threshold_or_scalar"])

    def test_gate_status_is_exposed(self):
        self.assertEqual(self.r.status, "EXPOSED")


if __name__ == "__main__":
    unittest.main()
