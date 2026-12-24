import unittest
import numpy as np
from pilot1_b1 import (
    P_STAY, OBS_ACC, HORIZONS, analytic_memory_witness,
    generate_sequences, future_y1_prob_from_belief,
    RNN_GROUPINGS, FF_GROUPINGS, all_bipartitions,
)

class Pilot1B1ContractTests(unittest.TestCase):
    def test_memory_witness_changes_action(self):
        w = analytic_memory_witness()
        self.assertTrue(w["history_changes_action"])
        self.assertEqual(w["posterior_W1"], "11/26")
        self.assertEqual(w["bayes_action"], 0)
        self.assertEqual(w["current_observation"], 1)

    def test_future_probability_is_nontrivial_and_contract_horizons_fixed(self):
        self.assertEqual(HORIZONS, (1,2,4))
        b = np.array([0.1, 0.9])
        vals = [future_y1_prob_from_belief(b, h) for h in HORIZONS]
        self.assertTrue(all(v[0] < 0.5 < v[1] for v in vals))

    def test_dataset_is_reproducible(self):
        a = generate_sequences(32, 12, 123)
        b = generate_sequences(32, 12, 123)
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])

    def test_factorizations_are_frozen(self):
        self.assertEqual(RNN_GROUPINGS["fine"], tuple((i,) for i in range(8)))
        self.assertEqual(RNN_GROUPINGS["pairs"], ((0,1),(2,3),(4,5),(6,7)))
        self.assertEqual(FF_GROUPINGS["pairs"], ((0,1),(2,3)))
        self.assertEqual(len(all_bipartitions(RNN_GROUPINGS["pairs"])), 7)

if __name__ == "__main__":
    unittest.main()
