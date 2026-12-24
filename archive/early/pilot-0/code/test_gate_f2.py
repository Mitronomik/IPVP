import unittest

from gate_f2_exact import run_gate_f2


class GateF2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run_gate_f2()

    def test_similarity_transform_is_exact_closed_loop_isomorphism(self):
        t = self.r.checks["transform"]
        self.assertTrue(t["invertible_and_similarity_algebra_exact"])
        self.assertTrue(t["step_conjugacy_all_16_state_input_cases_exact"])
        self.assertTrue(t["q0_equals_original_predictive_parity_exact"])
        self.assertTrue(t["native_policy_preserved_exact"])
        self.assertTrue(t["full_72_state_closed_loop_kernels_isomorphic_exact"])

    def test_predictive_support_changes_basis_without_changing_whole_prediction(self):
        for h in ("1", "2", "4"):
            p = self.r.checks["predictive_profiles"][h]
            self.assertEqual(p["original_predictive_supports"], ((0, 1, 2),))
            self.assertEqual(p["transformed_predictive_supports"], ((0,),))
            self.assertTrue(p["whole_state_J_equal_numeric"])
            self.assertTrue(p["support_switch_exact"])

    def test_recurrence_verdict_changes_under_coordinate_factorization(self):
        x = self.r.checks["recurrence_factorization_dependence"]
        self.assertTrue(x["original_full_support_strongly_connected"])
        self.assertTrue(x["original_I1_all_preregistered_cuts_reciprocal_exact"])
        self.assertFalse(x["transformed_full_block_strongly_connected"])
        self.assertEqual(x["transformed_predictive_support"], (0,))
        self.assertFalse(x["transformed_predictive_support_strongly_connected"])
        self.assertFalse(x["transformed_q0_vs_rest_probe"]["reciprocal_exact"])
        self.assertEqual(x["transformed_q0_vs_rest_probe"]["E_binary_probe_bits"], 0.0)

    def test_f2_exposes_i1_as_factorization_dependent_positive_control(self):
        self.assertEqual(self.r.status, "EXPOSED")
        i = self.r.checks["interpretation"]
        self.assertTrue(i["I1_positive_integration_verdict_coordinate_dependent"])
        self.assertTrue(i["does_not_refute_fixed_physical_factorization"])
        self.assertTrue(i["does_refute_using_abstract_state_bits_as_unanchored_physical_components"])
        self.assertFalse(i["new_scalar_added"])


if __name__ == "__main__":
    unittest.main()
