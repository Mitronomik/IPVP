import unittest

from gate_mg1_exact import (
    ALL_FACTORIZATIONS,
    EVALUABLE_FACTORIZATIONS,
    EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS,
    cover_refinement_pairs,
    run_gate_mg1,
    strict_refinement_pairs,
)


class GateMG1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = run_gate_mg1()
        cls.c = cls.r.checks

    def test_complete_partition_lattice_is_retained_without_scale_selection(self):
        self.assertEqual(len(ALL_FACTORIZATIONS), 15)
        self.assertEqual(len(EVALUABLE_FACTORIZATIONS), 14)
        self.assertEqual(self.c["definition"]["factorizations_by_block_count"], {4: 1, 3: 6, 2: 7, 1: 1})
        self.assertEqual(len(strict_refinement_pairs()), 31)
        self.assertEqual(len(cover_refinement_pairs()), 24)
        self.assertEqual(self.c["definition"]["trivial_one_block_status"], "NA_no_internal_cut")

    def test_cut_deletion_monotonicity_is_exact(self):
        m = self.c["cut_deletion_monotonicity"]
        self.assertTrue(m["all_coarse_cut_families_are_subsets_of_finer_cut_families_exact"])
        self.assertEqual(m["ring_pass_to_fail_violations"], ())
        self.assertEqual(m["hidden_sink_pass_to_fail_violations"], ())

    def test_robust_ring_passes_all_14_evaluable_factorizations(self):
        rr = self.c["robust_ring"]
        self.assertTrue(rr["all_14_evaluable_factorizations_pass"])
        self.assertEqual(len(rr["pass_factorizations"]), 14)
        self.assertEqual(rr["counts_by_block_number"], {
            4: {"pass": 1, "fail": 0, "total": 1},
            3: {"pass": 6, "fail": 0, "total": 6},
            2: {"pass": 7, "fail": 0, "total": 7},
        })

    def test_hidden_sink_has_preregistered_mixed_multigranular_profile(self):
        hs = self.c["hidden_sink"]
        self.assertEqual(hs["pass_factorizations"], EXPECTED_HIDDEN_SINK_PASS_FACTORIZATIONS)
        self.assertEqual(len(hs["pass_factorizations"]), 4)
        self.assertEqual(len(hs["fail_factorizations"]), 10)
        self.assertEqual(hs["counts_by_block_number"], {
            4: {"pass": 0, "fail": 1, "total": 1},
            3: {"pass": 0, "fail": 6, "total": 6},
            2: {"pass": 4, "fail": 3, "total": 7},
        })
        self.assertTrue(hs["mixed_multigranular_profile"])
        self.assertEqual(hs["fail_to_pass_cover_flip_count"], 10)

    def test_gate_status_is_exposed_without_new_scalar(self):
        self.assertEqual(self.r.status, "EXPOSED")
        i = self.c["interpretation"]
        self.assertTrue(i["primary_object_is_full_multigranular_profile"])
        self.assertTrue(i["do_not_reduce_profile_to_any_all_min_max"])
        self.assertTrue(i["does_not_solve_physical_factorization_anchor"])
        self.assertTrue(i["does_not_choose_best_scale"])


if __name__ == "__main__":
    unittest.main()
