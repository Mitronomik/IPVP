import unittest
from fractions import Fraction as F

from gate_x3_exact import (
    EPS_CONFIRM,
    run_gate_x3,
    separating_cut_bridge_tv,
    weak_bridge_cut_profile,
)


class GateX3Tests(unittest.TestCase):
    def test_x3_exposes_binary_subject_integrity_gate(self):
        r = run_gate_x3()
        self.assertEqual(r.status, "EXPOSED")
        self.assertTrue(r.checks["predictive_nontrivial_exact"])
        self.assertFalse(r.checks["disconnected_eps0_probe_irreducible"])
        self.assertTrue(r.checks["weak_bridge_probe_irreducible_all_cuts"])
        self.assertFalse(r.checks["X2_same_block_decision_at_eps0"])
        self.assertTrue(r.checks["X2_same_block_decision_at_eps_confirmatory"])

    def test_separating_fault_line_strength_is_exactly_eps(self):
        tv = separating_cut_bridge_tv(EPS_CONFIRM)
        self.assertEqual(tv["tape_to_lfsr_TV_exact"], EPS_CONFIRM)
        self.assertEqual(tv["lfsr_to_tape_TV_exact"], EPS_CONFIRM)

    def test_no_posthoc_threshold_family_identity(self):
        for eps in (F(1, 4), F(1, 16), F(1, 64), F(1, 256)):
            tv = separating_cut_bridge_tv(eps)
            self.assertEqual(tv["tape_to_lfsr_TV_exact"], eps)
            self.assertEqual(tv["lfsr_to_tape_TV_exact"], eps)

    def test_confirmatory_all_cut_profile_has_exact_reciprocal_witnesses(self):
        p = weak_bridge_cut_profile(EPS_CONFIRM)
        self.assertEqual(p["n_cuts"], 31)
        self.assertTrue(p["probe_irreducible_all_cuts"])
        for cut in p["cuts"]:
            self.assertTrue(cut["reciprocal_at_some_preregistered_horizon"])


if __name__ == "__main__":
    unittest.main()
