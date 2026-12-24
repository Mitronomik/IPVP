import unittest

from gate_rf_h_exact import run_gate_rf_h


class GateRFHTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_gate_rf_h()

    def test_gate_r_passes_exact_controls(self):
        self.assertTrue(self.result.gate_r_passed, self.result.checks["gate_R"])
        r = self.result.checks["gate_R"]
        self.assertEqual(r["ff_E_probe_bits_exact"], 0)
        self.assertEqual(r["reciprocal_E_probe_bits_exact"], 1)

    def test_gate_f_protocol_transfer_passes(self):
        self.assertTrue(self.result.gate_f_passed, self.result.checks["gate_F"])
        f = self.result.checks["gate_F"]
        self.assertTrue(f["uniform_16_state_ensemble_exact"])
        self.assertTrue(f["all_micro_intervention_budgets_valid"])
        self.assertTrue(f["all_channel_rows_stochastic_exact"])
        self.assertTrue(f["all_capacity_solvers_converged_within_tolerance"])

    def test_inert_history_is_predictive_but_not_reciprocal(self):
        self.assertTrue(self.result.history_control_passed, self.result.checks["inert_history_control"])
        h = self.result.checks["inert_history_control"]
        self.assertGreater(h["J_tape_bits"], 0.0)
        self.assertEqual(h["recurrence"]["C_to_T_capacity_bits_exact"], 1)
        self.assertEqual(h["recurrence"]["T_to_C_capacity_bits_exact"], 0)
        self.assertEqual(h["recurrence"]["E_probe_bits_exact"], 0)

    def test_history_predictive_value_matches_gate_s1_reference(self):
        h = self.result.checks["inert_history_control"]
        self.assertAlmostEqual(h["J_tape_bits"], 0.001634755365, places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
