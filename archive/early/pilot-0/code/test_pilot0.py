import unittest
from pilot0_exact import run_gates


class Pilot0GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = run_gates()

    def test_gate_k(self):
        self.assertTrue(self.results["K"].passed, self.results["K"].checks)

    def test_gate_d(self):
        self.assertTrue(self.results["D"].passed, self.results["D"].checks)

    def test_gate_c(self):
        self.assertTrue(self.results["C"].passed, self.results["C"].checks)

    def test_gate_p(self):
        self.assertTrue(self.results["P"].passed, self.results["P"].checks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
