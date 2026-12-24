import unittest
from fractions import Fraction as F

from gate_x1_exact import run_gate_x1


class GateX1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_gate_x1()
        cls.c = cls.result.checks

    def test_frankenstein_exposes_naive_conjunction(self):
        self.assertEqual(self.result.status, "EXPOSED")
        self.assertTrue(self.c["naive_nonzero_predictive_and_some_nonzero_recurrence"])

    def test_predictive_information_lives_in_history_not_lfsr(self):
        self.assertGreater(self.c["J_history_bits"], 0.0)
        self.assertGreater(self.c["J_product_bits"], 0.0)
        self.assertAlmostEqual(self.c["J_product_bits"], self.c["J_history_bits"], places=14)
        self.assertEqual(self.c["J_lfsr_external_bits"], 0.0)
        self.assertTrue(self.c["LFSR_external_conditional_independence_exact"])
        self.assertTrue(self.c["F_independent_of_LFSR_given_history_current_exact"])
        self.assertEqual(self.c["J_LFSR_future_given_history_current_bits"], 0.0)

    def test_full_cut_profile_exposes_disconnection(self):
        cuts = self.c["cut_profile"]
        self.assertEqual(cuts["disconnect_E_probe_bits_exact"], F(0))
        self.assertEqual(cuts["lfsr_loop_E_probe_bits_exact"], F(1))
        self.assertTrue(self.c["predictive_and_recurrent_supports_physically_disjoint"])


if __name__ == "__main__":
    unittest.main()
