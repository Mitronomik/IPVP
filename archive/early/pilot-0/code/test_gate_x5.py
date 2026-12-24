import unittest

from gate_x5_exact import run_gate_x5


class GateX5Tests(unittest.TestCase):
    def test_x5_exposes_nonunique_support_selection(self):
        r = run_gate_x5()
        self.assertEqual(r.status, "EXPOSED")
        self.assertTrue(r.checks["selection_dependence_hybrid_exact"])

    def test_full_redundant_support_family_is_retained(self):
        r = run_gate_x5()
        self.assertEqual(
            r.checks["observed_predictive_supports"],
            ((0, 1), (0, 3), (1, 2), (2, 3)),
        )
        self.assertTrue(r.checks["support_family_matches_exact"])

    def test_all_rule_rejects_even_two_recurrent_redundant_copies(self):
        r = run_gate_x5()
        double = r.checks["two_recurrent_redundant_copies"]
        self.assertEqual(
            double["support_recurrence_map"],
            {(0, 1): True, (0, 3): False, (1, 2): False, (2, 3): True},
        )
        self.assertTrue(r.checks["double_natural_copy_modules_both_recurrent_exact"])
        self.assertTrue(r.checks["double_mixed_minimal_supports_nonrecurrent_exact"])
        self.assertTrue(r.checks["ALL_support_rule_rejects_two_recurrent_copy_system"])

    def test_any_rule_is_nonidentifying_between_hybrid_and_double(self):
        r = run_gate_x5()
        hybrid = r.checks["one_recurrent_one_passive_redundant_copy"]
        double = r.checks["two_recurrent_redundant_copies"]
        self.assertTrue(hybrid["any_support_recurrent"])
        self.assertTrue(double["any_support_recurrent"])
        self.assertTrue(r.checks["ANY_support_rule_same_for_hybrid_and_double"])


if __name__ == "__main__":
    unittest.main()
