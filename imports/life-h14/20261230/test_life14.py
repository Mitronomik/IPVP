"""Protocol boundaries, shadow isolation and tamper checks for Life-H14."""
from copy import deepcopy
import unittest
import numpy as np
import audit14 as audit
import life14 as exp


class Gate(unittest.TestCase):
    def test_strict_positive_net(self):
        for p in [-1, 0, np.nextafter(0., 1.)]:
            self.assertEqual(exp.decision('net', True, p, []), p > 0)

    def test_cap_disables_all_gates(self):
        for mode in ('net', 'open', 'hold', 'slow'):
            self.assertFalse(exp.decision(mode, False, 1, [1,1,1]))

    def test_slow_requires_two_of_three_complete(self):
        for flags, result in [([1,1], False), ([1,0,0], False), ([0,1,1], True),
                              ([1,0,1], True), ([1,1,0], True), ([1,1,1], True)]:
            self.assertEqual(exp.decision('slow', True, -1, flags), result)

    def test_first_exact_threshold(self):
        accept = exp.L.accepted
        self.assertTrue(accept([1, .95], [1, .99], [[1, 1.05]]*4, 0, False))
        self.assertFalse(accept([1, np.nextafter(.95, 1.)], [1, 0], [], 0, False))
        self.assertFalse(accept([0, 0], [1, 0], [], 0, False))

    def test_fresh_must_improve(self):
        for fresh in (None, [1, 1], [1, 1.01]):
            self.assertFalse(exp.L.accepted([1, .9], fresh, [], 0, False))

    def test_worst_memory_blocks_admission(self):
        archive = [[1., .50]]*3 + [[1., np.nextafter(1.05, 2.)]]
        self.assertFalse(exp.L.accepted([1, .9], [1, .99], archive, 0, False))

    def test_feature_order_and_epsilon(self):
        x = exp.features(6, .06, 0., .03, .04, [1, 0, 1])
        np.testing.assert_allclose(x, [6, .06, 0, .03, -.03, .03/1e-12, .04, -.01, 2/3])

    def test_intercept_and_constant_columns(self):
        data = np.ones((9, 9))
        model = exp.fit(data, np.arange(9.))
        np.testing.assert_array_equal(model['scale'], np.full(9, 1e-9))
        self.assertAlmostEqual(exp.predict(model, data[0]), 4.)


class Simulation(unittest.TestCase):
    def setUp(self):
        self.init = exp.get_start(2026122902, 0)
        self.net = audit.arrayfile(audit.HERE / 'results/controller.npz')
        self.seed = 2026123021
        self.k, self.hist = exp.context(self.seed, 0, 2026122902)
        self.sample = exp.d0.world(audit.rng(self.seed, 0, 1, 10), 48, 0)
        self.inputs = exp.data(self.sample, self.hist)

    def step(self, state, mode, panels=None, key=30):
        return exp.grow_step(mode, state, *(self.inputs if panels is None else panels),
                             audit.rng(self.seed, 0, 1, key), self.net)

    def test_batch_and_memory_split(self):
        ids = np.arange(48)
        data = (ids, ids)
        batch, val, fresh, old = exp.data(data, [(ids+100*i, ids) for i in range(1,5)])
        self.assertEqual(len(batch[0]), 40)
        self.assertEqual(len(old), 4)
        np.testing.assert_array_equal(batch[0][:24], ids[:24])
        np.testing.assert_array_equal(val[0], ids[24:36])
        np.testing.assert_array_equal(fresh[0], ids[36:])
        for i, archive in enumerate(old, 1):
            np.testing.assert_array_equal(archive[0], 100*i + ids[36:40])
            self.assertFalse(set(archive[0]).intersection(batch[0]))

    def test_shadow_never_changes_hold(self):
        a, b = deepcopy(self.init), deepcopy(self.init)
        closed, _, p, _ = self.step(a, 'hold')
        opened, _, _, q = self.step(b, 'open')
        self.assertTrue(closed['admit'] and opened['accepted'])
        self.assertFalse(closed['accepted'])
        self.assertIs(p, a['model'])
        self.assertIs(q, b['model'])
        self.assertEqual(b['model'].n - a['model'].n, 3)
        self.assertEqual(opened['mac'] - closed['mac'], closed['extra'])
        c = deepcopy(self.init)
        self.step(c, 'hold', key=99)
        np.testing.assert_array_equal(exp.pack(c['model']), exp.pack(a['model']))

    def test_changing_fresh_and_trial_cannot_change_net_decision(self):
        a, b = deepcopy(self.init), deepcopy(self.init)
        batch, val, fresh, old = self.inputs
        replacement = (fresh[0], -fresh[1])
        before, x, _, _ = self.step(a, 'net')
        after, y, _, _ = self.step(b, 'net', (batch, val, replacement, old), key=77)
        np.testing.assert_array_equal(x, y)
        for key in ('ask', 'estimate'):
            self.assertEqual(before[key], after[key])

    def test_caps_and_controller_charge(self):
        self.init['model'] = exp.d0.RNN.new(12, audit.rng(self.seed,0,0,0))
        result, _, p, q = self.step(self.init, 'net')
        self.assertIs(p, q)
        self.assertEqual(result['extra'], 0)
        self.assertEqual(result['mac'], result['start'] + 160)
        self.assertLessEqual(result['mac'], 3400000)
        for key in ('available', 'ask', 'accepted', 'admit'):
            self.assertFalse(result[key])

    def test_exams_from_padded_tensor(self):
        panels = [exp.d0.world(audit.rng(self.seed,0,1,20+i),64,i) for i in range(2)]
        for n in (3,6,9,12):
            m = exp.d0.RNN.new(n, audit.rng(self.seed,0,n,0))
            np.testing.assert_allclose(audit.exams(exp.pack(m), n, panels),
                                       [m.loss(x) for x in panels], atol=1e-12, rtol=0)


class ArchiveChecks(unittest.TestCase):
    def setUp(self):
        self.data = audit.arrayfile(audit.HERE / 'results/fork_0_00.npz')
        self.k = audit.basic_checks(self.data, 0, 0)

    def test_last_shared_weight_checked(self):
        self.data['weights'][1,0,self.k,0] += 1
        with self.assertRaises(AssertionError):
            audit.basic_checks(self.data, 0, 0)

    def test_last_shared_input_checked(self):
        self.data['inputs'][1,self.k-1,0] += 1
        with self.assertRaises(AssertionError):
            audit.basic_checks(self.data, 0, 0)

    def test_width_without_acceptance(self):
        self.data['records'][1,1,-1,6] = 3
        with self.assertRaises(AssertionError):
            audit.basic_checks(self.data, 0, 0)

    def test_forged_ids(self):
        self.data['ids'][0] = 2026123011
        with self.assertRaises(AssertionError):
            audit.basic_checks(self.data, 0, 0)

    def test_excess_mac(self):
        self.data['records'][1,0,-1,7] = 3400001
        with self.assertRaises(AssertionError):
            audit.basic_checks(self.data, 0, 0)

    def test_padding_must_be_zero(self):
        with self.assertRaises(AssertionError):
            audit.parts(np.ones(230), 9)


if __name__ == '__main__':
    unittest.main()
