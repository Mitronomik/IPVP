import unittest
from gate_s_exact import run_gate_s


class GateSExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_gate_s()

    def test_gate_s_resolved(self):
        self.assertEqual(self.result.status, "RESOLVED_CANDIDATE_SURVIVES_TOY", self.result.checks)

    def test_minimal_no_go_pair(self):
        self.assertTrue(self.result.checks["minimal_interface_memory_changes_prediction_exact"])
        self.assertTrue(self.result.checks["minimal_omniscient_conditioning_removes_memory_effect_exact"])

    def test_memory_toy_positive_controlled_relevance(self):
        for h in (1, 2, 4):
            self.assertFalse(self.result.checks[f"H{h}_conditional_independence_exact"])
            self.assertTrue(self.result.checks[f"H{h}_exact_dependence_witness_exists"])
            self.assertTrue(self.result.checks[f"H{h}_J_positive"])
            self.assertTrue(self.result.checks[f"H{h}_morph_diff_exact"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
