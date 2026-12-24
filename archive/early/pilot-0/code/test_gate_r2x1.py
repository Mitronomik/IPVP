import unittest
from fractions import Fraction as F

from gate_r2x1_exact import run_gate_r2x1


class GateR2X1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_gate_r2x1()

    def test_gate_passes(self):
        self.assertTrue(self.result.passed, self.result.checks)

    def test_identity_reset_are_zero_zero_controls(self):
        r = self.result.checks["identity_reset_recurrence"]
        p = self.result.checks["identity_reset_prediction"]
        self.assertEqual(r["identity"]["E_probe_bits_exact"], 0)
        self.assertEqual(r["reset"]["E_probe_bits_exact"], 0)
        self.assertTrue(p["identity_conditional_independence_exact"])
        self.assertTrue(p["reset_conditional_independence_exact"])
        self.assertEqual(p["identity_J_bits"], 0.0)
        self.assertEqual(p["reset_J_bits"], 0.0)

    def test_history_shift_is_predictive_but_not_reciprocal(self):
        h = self.result.checks["history_shift"]
        self.assertTrue(h["predictive_dependence_exact"])
        self.assertEqual(h["witness_P_Y3eq1_given_H00_Y2eq0"], F(23, 56))
        self.assertEqual(h["witness_P_Y3eq1_given_H11_Y2eq0"], F(19, 40))
        self.assertGreater(h["J_shift_bits"], 0.0)
        self.assertAlmostEqual(h["J_shift_bits"], 0.0018856290470706293, places=15)
        self.assertEqual(h["recurrence"]["C_H1_to_H2_bits_exact"], 1)
        self.assertEqual(h["recurrence"]["C_H2_to_H1_bits_exact"], 0)
        self.assertEqual(h["recurrence"]["E_probe_bits_exact"], 0)

    def test_lfsr_is_reciprocal_but_not_external_predictive(self):
        l = self.result.checks["lfsr"]
        self.assertTrue(l["primitive_cycle_structure_exact"])
        self.assertEqual(l["zero_state_period"], 1)
        self.assertEqual(l["nonzero_periods"], (15,))
        self.assertTrue(l["external_conditional_independence_exact"])
        self.assertEqual(l["J_external_bits"], 0.0)
        self.assertTrue(l["recurrence"]["A_baseline_redundant_mixture_exact"])
        self.assertEqual(l["recurrence"]["C_A_to_B_bits_exact"], 1)
        self.assertEqual(l["recurrence"]["C_B_to_A_bits_exact"], 1)
        self.assertEqual(l["recurrence"]["E_probe_T1_bits_exact"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
