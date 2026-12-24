import unittest

from gate_x2_exact import run_gate_x2


class GateX2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_gate_x2()
        cls.c = cls.result.checks

    def test_gate_x2_passes_preregistered_pattern(self):
        self.assertEqual(self.result.status, "PASS")
        self.assertTrue(self.c["pattern_matches_preregistration"])

    def test_integrated_predictor_is_predictive_twin_of_passive_shift(self):
        self.assertTrue(self.c["integrated_predictive_joint_equals_passive_shift_exact"])
        self.assertTrue(self.c["integrated_J_equals_passive_shift_numeric"])
        self.assertGreater(self.c["integrated_recurrent_predictor"]["J_bits_display"], 0.0)

    def test_same_block_subject_integrity_rejects_three_negative_controls(self):
        self.assertFalse(self.c["passive_shift"]["subject_core_candidate"])
        self.assertFalse(self.c["independent_lfsr"]["subject_core_candidate"])
        self.assertFalse(self.c["frankenstein_product"]["subject_core_candidate"])
        self.assertTrue(self.c["integrated_recurrent_predictor"]["subject_core_candidate"])

    def test_full_horizon_profile_avoids_t1_lfsr_false_negative(self):
        self.assertTrue(self.c["lfsr_has_T1_masking_but_reciprocity_at_later_preregistered_horizon"])
        self.assertTrue(self.c["independent_lfsr"]["probe_irreducible_all_cuts"])


if __name__ == "__main__":
    unittest.main()
