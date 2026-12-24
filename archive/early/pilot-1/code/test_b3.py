import unittest
import pilot1_b1 as b1
import pilot1_b3 as b3


class Pilot1B3ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = b3.run_benchmark()

    def test_reuses_b1_physical_anchor_and_seed_contract(self):
        self.assertEqual(self.r.contract["model_seeds"], list(b1.MODEL_SEEDS))
        self.assertEqual(self.r.contract["probe_delta"], b1.PROBE_DELTA)
        self.assertEqual(self.r.contract["factorizations_rnn"], {k: [list(x) for x in v] for k, v in b1.RNN_GROUPINGS.items()})

    def test_full_absolute_profiles_are_retained(self):
        for model, rows in self.r.models.items():
            self.assertEqual(len(rows), len(b1.MODEL_SEEDS))
            for row in rows:
                self.assertEqual(set(row["influence_matrices"].keys()), {"1", "2", "4"})
                for gran in row["recurrence_temporal_profile"]:
                    self.assertIn("cuts", row["recurrence_temporal_profile"][gran])
                    self.assertIn("summary", row["recurrence_temporal_profile"][gran])

    def test_immediate_random_gt_gru_complete_at_both_granularities(self):
        for gran in ("fine", "pairs"):
            self.assertTrue(self.r.separation["immediate_T1"][gran]["complete_random_gt_gru"])

    def test_retention_gru_gt_random_complete_at_both_granularities(self):
        for gran in ("fine", "pairs"):
            self.assertTrue(self.r.separation["retention_T4_over_T1"][gran]["complete_gru_gt_random"])

    def test_gate_status(self):
        self.assertEqual(self.r.status, "PASS_TEMPORAL_RECURRENCE_PROFILE_SEPARATION")
        self.assertTrue(self.r.interpretation["no_more_is_better_claim"].startswith("Larger immediate"))


if __name__ == "__main__":
    unittest.main()
