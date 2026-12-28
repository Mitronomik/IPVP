import json
import unittest
import numpy as np
from agent14 import Agent, Skill, compress, block, rng, POLICIES
from lab14 import draw, schedule, command


class Tests(unittest.TestCase):
    def test_schedule(self):
        for s in range(10):
            laws = schedule(s)
            self.assertEqual(len(laws), 14)
            self.assertEqual(sorted(len(k) for k in laws[:7]), [0] + [1] * 6)
            self.assertEqual(sorted(len(k) for k in laws[7:13]), [1] * 3 + [2] * 3)

    def test_input_budget(self):
        data, exam = draw(23, 0, (0,))
        a = Agent(23)
        with self.assertRaises(ValueError):
            a.observe(*exam, 0)
        a.observe(*data, 1)
        self.assertEqual(a.skills[0].x.shape, (48, 4))

    def test_all_policies(self):
        xy, _ = draw(7, 0, (0,))
        for p in POLICIES:
            a = Agent(7, p)
            r = a.observe(*xy, 1)
            np.testing.assert_array_equal(xy[0], a.skills[0].x)
            np.testing.assert_array_equal(xy[1], a.skills[0].y)
            if p == "agent":
                first = r["fresh"]
            np.testing.assert_array_equal(first, r["fresh"])

    def test_merge_and_rewire(self):
        xy, _ = draw(5, 2, (1,))
        w = rng(5).normal(size=(8, 4))
        bank = {0: w, 1: w.copy()}
        skills = [Skill.fitted(*xy, ids, bank) for ids in ((0,), (1,), (0, 1))]
        result = compress(bank, skills, 0, 1, 2)
        self.assertEqual(set(result["bank"]), {2})
        for s in result["skills"]:
            self.assertEqual(s.ids, (2,))
            self.assertEqual(s.c.shape, (8, 2))
        self.assertEqual(set(bank), {0, 1})
        self.assertEqual(skills[-1].ids, (0, 1))
        np.testing.assert_array_equal(bank[0], bank[1])

    def test_two_paths(self):
        xy, exam = draw(43, 1, (0, 2))
        bank = {i: rng(i).normal(size=(8, 4)) for i in range(2)}
        s = Skill.fitted(*xy, (0, 1), bank)
        x = exam[0]
        np.testing.assert_allclose(
            s.predict(x, bank) - s.predict(x, bank, 0),
            block(x, bank[0]) @ s.c[4:8],
            atol=1e-12,
        )

    def test_no_exam_input(self):
        a, b = Agent(15), Agent(15)
        xy, exam = draw(15, 1, (0,))
        a.observe(*xy, 1)
        exam[1][:] = 999
        b.observe(*xy, 1)
        self.assertEqual(a.state(), b.state())

    def test_resume(self):
        a = Agent(26)
        for t, k in enumerate(schedule(26)):
            if t == 7:
                b = Agent.load(json.loads(json.dumps(a.state())))
            xy, _ = draw(26, t, k, novel=t == 13)
            a.observe(*xy, command(26, t))
            if t >= 7:
                b.observe(*xy, command(26, t))
        self.assertEqual(a.state(), b.state())
        with self.assertRaises(ValueError):
            a.observe(*xy, 0)
