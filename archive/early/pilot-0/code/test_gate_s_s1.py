import unittest
from gate_s_s1_confirmatory import run_s1


class GateSConfirmatoryS1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.passed, cls.checks = run_s1()

    def test_s1_passes(self):
        self.assertTrue(self.passed, self.checks)

    def test_exact_preregistered_posteriors(self):
        self.assertTrue(self.checks["posterior_expected_Z0_exact"])
        self.assertTrue(self.checks["posterior_expected_Z1_exact"])

    def test_exact_preregistered_predictions(self):
        self.assertTrue(self.checks["prediction_expected_Z0_exact"])
        self.assertTrue(self.checks["prediction_expected_Z1_exact"])
        self.assertTrue(self.checks["interface_prediction_diff_exact"])

    def test_omniscient_collapse(self):
        self.assertTrue(self.checks["omniscient_prediction_equal_across_Z_exact"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
