import unittest

from gate_i1_exact import run_gate_i1


class GateI1Tests(unittest.TestCase):
    def test_common_sandbox_twins_are_distributionally_equivalent(self):
        r = run_gate_i1()
        self.assertEqual(r.status, "PASS")
        tr = r.checks["trajectory_equivalence"]
        self.assertTrue(tr["full_single_time_state_distributions_equal_t0_to_t32_exact"])
        self.assertTrue(tr["external_marginals_equal_t0_to_t32_exact"])
        self.assertTrue(tr["parity_external_marginals_equal_t0_to_t32_exact"])
        self.assertTrue(tr["q_eval_equal_exact"])

    def test_causal_death_and_viability_match_exact(self):
        r = run_gate_i1()
        d = r.checks["causal_death"]
        self.assertTrue(d["passive_DK_equals_all_dagger_internal_states"])
        self.assertTrue(d["recurrent_DK_equals_all_dagger_internal_states"])
        self.assertTrue(d["DK_equal_exact"])
        self.assertEqual(d["DK_size"], 8)
        self.assertTrue(r.checks["native_viability"]["full_statewise_profiles_equal_exact"])

    def test_same_three_bit_predictive_support_at_all_preregistered_horizons(self):
        r = run_gate_i1()
        self.assertTrue(r.checks["native_policy_physically_reads_memory_exact"])
        for h in (1, 2, 4):
            d = r.checks["controlled_prediction"][h]
            self.assertTrue(d["predictive_joint_equal_exact"])
            self.assertEqual(d["passive_predictive_supports"], ((0, 1, 2),))
            self.assertEqual(d["recurrent_predictive_supports"], ((0, 1, 2),))
            self.assertGreater(d["J_passive_bits"], 0.0)
            self.assertAlmostEqual(d["J_passive_bits"], d["J_recurrent_bits"], places=14)
            self.assertTrue(d["pass"])

    def test_recurrence_is_the_only_preregistered_separation(self):
        r = run_gate_i1()
        rec = r.checks["recurrence_probe"]
        self.assertTrue(rec["passive_all_cuts_nonreciprocal_exact"])
        self.assertTrue(rec["passive_all_binary_probe_capacities_zero"])
        self.assertTrue(rec["recurrent_all_cuts_reciprocal_exact"])
        self.assertTrue(rec["recurrent_all_binary_probe_capacities_one_bit"])
        for d in rec["recurrent"].values():
            self.assertTrue(d["reciprocal_exact"])
            self.assertEqual(d["forward"]["capacity_bits_if_identity_or_constant"], 1.0)
            self.assertEqual(d["reverse"]["capacity_bits_if_identity_or_constant"], 1.0)


if __name__ == "__main__":
    unittest.main()
