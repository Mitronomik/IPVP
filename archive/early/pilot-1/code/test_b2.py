import unittest
import numpy as np

import pilot1_b1 as b1
import pilot1_b2 as b2


class Pilot1B2ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = b2.run_benchmark()

    def test_reuses_b1_anchor_and_seed_contract(self):
        self.assertEqual(b2.BACKGROUND_N, b1.PROBE_BACKGROUNDS)
        self.assertEqual(b2.DELTA, b1.PROBE_DELTA)
        self.assertEqual(tuple(self.result.contract["model_seeds"]), b1.MODEL_SEEDS)

    def test_full_physical_probe_profiles_are_retained(self):
        for arch, units in [("ff_delay", b1.DELAY), ("random_reservoir", b1.HIDDEN), ("trained_gru", b1.HIDDEN)]:
            for row in self.result.models[arch]:
                prof = row["predictive_dynamics_profile"]
                self.assertEqual(len(prof["natural"]["residuals"]), b2.BACKGROUND_N)
                self.assertEqual(len(prof["perturbation"]["probes"]), 2 * units)
                for p in prof["perturbation"]["probes"]:
                    self.assertEqual(len(p["residuals"]), b2.BACKGROUND_N)

    def test_natural_gru_random_complete_separation(self):
        rn = [x["predictive_dynamics_profile"]["natural"]["mean_abs"] for x in self.result.models["random_reservoir"]]
        gn = [x["predictive_dynamics_profile"]["natural"]["mean_abs"] for x in self.result.models["trained_gru"]]
        self.assertLess(max(gn), min(rn))

    def test_anchored_perturbation_gru_random_complete_separation(self):
        rp = [x["predictive_dynamics_profile"]["perturbation"]["mean_abs"] for x in self.result.models["random_reservoir"]]
        gp = [x["predictive_dynamics_profile"]["perturbation"]["mean_abs"] for x in self.result.models["trained_gru"]]
        self.assertLess(max(gp), min(rp))
        self.assertEqual(self.result.status, "PASS_PREDICTIVE_DYNAMICS_SEPARATION")


if __name__ == "__main__":
    unittest.main()
