import unittest

from gate_a1_exact import run_gate_a1


class GateA1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run_gate_a1()

    def test_same_physical_interventions_are_conjugate_under_coordinate_relabeling(self):
        x = self.r.checks["same_physics_under_coordinate_relabeling"]
        self.assertTrue(x["single_latch_intervention_conjugacy_exact"])
        self.assertTrue(x["post_intervention_full_closed_loop_rows_conjugate_exact"])

    def test_coordinatewise_q_interventions_are_not_the_transported_physical_family(self):
        x = self.r.checks["intervention_family_identifiability"]
        self.assertEqual(x["physical_single_z_latch_family_size"], 6)
        self.assertEqual(x["transported_physical_family_in_q_size"], 6)
        self.assertEqual(x["coordinate_q_harddo_family_size"], 6)
        self.assertFalse(x["transported_physical_family_equals_coordinate_q_family"])
        self.assertEqual(x["family_overlap_count"], 0)
        self.assertTrue(x["zero_overlap_exact"])

    def test_q0_coordinate_do_requires_state_dependent_physical_operation(self):
        w = self.r.checks["intervention_family_identifiability"]["q0_coordinate_witness"]
        self.assertFalse(w["matches_any_transported_single_z_latch_overwrite"])
        self.assertIn("state-dependent", w["physical_z_form"])

    def test_anchor_interpretation_is_conditional_not_a_solution(self):
        x = self.r.checks["interpretation"]
        self.assertTrue(x["F2_basis_attack_is_blocked_if_Xi_phys_is_fixed_to_actual_latches"])
        self.assertTrue(x["q_coordinates_are_not_new_physical_components_under_same_Xi_phys"])
        self.assertTrue(x["does_not_solve_anchor_problem"])
        self.assertTrue(x["does_not_make_recurrence_coordinate_invariant_without_anchor"])
        self.assertFalse(x["new_scalar_added"])

    def test_gate_status(self):
        self.assertEqual(self.r.status, "PASS_CONDITIONAL_ON_PHYSICAL_INTERVENTION_ANCHOR")


if __name__ == "__main__":
    unittest.main()
