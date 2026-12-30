"""Deterministic unit fixtures, no research panels or training data."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agent import Agent
from bridge import parent_args, original
from evaluate import measure
from learn import act, collect, examples, history, train
from planner import Planner, Record, View, QUERY, batch, choose_plan
import run
from simulator import Step

SEED = original.JOBS[0]
DESC = original.describe(np.array([[0, 1, 1], [0, 2, 2], [1, 3, 3]]))


def fixture(n):
    return [
        Step(
            DESC,
            i % 2,
            0.0,
            0,
            lambda j: 1 - j,
            lambda j: 0,
            np.array([0.1, 0.2]),
            np.array([0.05, 0.15]),
            0,
            i,
        )
        for i in range(n)
    ]


def scripted():
    # Fixed biases demand address 0 now, then address 1 on the provisional plan.
    model = Planner()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.head[-1].bias[1] = 1.0
        model.head[-1].bias[3 + 3 + 2] = 1.0
    return model


def agent(mode="full"):
    return Agent(*parent_args(SEED), model=scripted(), mode=mode)


class AgentTests(unittest.TestCase):
    def test_paid_once_then_replan_or_keep(self):
        for mode, second in [("full", 0), ("current", 0), ("commit", 1)]:
            p = agent(mode)
            calls = []
            for step in fixture(2):
                event = act(p, replace(step, check=lambda j: calls.append(j) or 1))
                self.assertEqual(len(p.journal), step.t)
                self.assertEqual(event[2], 119 - step.t)
                with self.assertRaises(RuntimeError):
                    act(p, step)
                p.observe(step.feedback)
                with self.assertRaises(RuntimeError):
                    p.observe(step.feedback)
            self.assertEqual(calls, [0, second])
            self.assertEqual(p.trace["prior"], 2)
            self.assertEqual(p.trace["revised"], mode != "commit")
            self.assertEqual(len(p.journal), 2)
            self.assertIsNone(p.plan)
            self.assertAlmostEqual(p.journal[0].gain, -0.102)
            self.assertEqual(len(p.view.events), 1)

    def test_new_feedback_alone_can_reverse_second_choice(self):
        p = agent()
        # A controlled path through the learned reader via answer_error.
        with torch.no_grad():
            p.model.value.weight[0, 9] = 1.0
            p.model.head[0].weight[0, QUERY] = 1.0
            p.model.head[2].weight[2, 0] = 6.0
        other = deepcopy(p)
        step, following = fixture(2)
        for a, b in [(p, 1), (other, 0)]:
            act(a, replace(step, check=lambda j: b))
            a.observe(step.feedback)
        self.assertEqual(p.plan, other.plan)
        self.assertEqual(act(p, following)[6], 1)
        self.assertEqual(act(other, following)[6], 0)

    def test_hidden_answer_keeps_metadata_but_no_content(self):
        p = agent()
        other = deepcopy(p)
        step = fixture(1)[0]
        for a, b in [(p, 1), (other, 0)]:
            act(a, replace(step, check=lambda j: b))
            a.observe(step.feedback, hide=True)
            self.assertEqual(a.sample.age, [0, 48])
            self.assertEqual(a.sample.rows, [[], []])
            self.assertEqual(a.sample.last, 0)
            self.assertEqual(a.base.base.left, 119)
            self.assertEqual(a.memory.s[0, 0, 3], 0)
            self.assertEqual(a.memory.s[2, 0, 3], 0)
            self.assertIsNone(a.journal[0].gain)
        np.testing.assert_array_equal(p.state(), other.state())
        self.assertEqual(p.journal, other.journal)
        self.assertEqual(p.plan, other.plan)

    def test_no_service_without_money_or_after_horizon(self):
        p = agent()
        p.base.base.left = 1
        first, second = fixture(2)
        act(p, first)
        self.assertIsNone(p.plan)
        p.observe(first.feedback)

        def fail(j):
            self.fail("Unauthorized service")

        self.assertEqual(act(p, replace(second, check=fail, audit=fail))[6:], (-1, 0))
        p.observe(second.feedback)
        p.base.base.t = 320
        with self.assertRaises(RuntimeError):
            act(p, replace(second, t=320, check=fail, audit=fail))

    def test_memory_long_history_mask_and_address_reads(self):
        records = tuple(
            Record(i, 0, i % 2, True, 0.1, 0.4, False, bool(i % 2), float(i))
            for i in range(64)
        )
        v = View((0.0,) * QUERY, records, 64)
        self.assertEqual(len(v.rows("full")), 64)
        self.assertEqual(len(v.rows("recent")), 12)
        self.assertEqual(v.rows("blank"), [])
        self.assertEqual(v.rows("shuffled")[0][:9], v.rows("full")[0][:9])
        self.assertNotEqual(v.rows("shuffled")[0][9:], v.rows("full")[0][9:])
        with self.assertRaises(ValueError):
            replace(v, t=63).rows("full")
        model = Planner()
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.query.bias[0] = 1
            model.query.bias[8] = -1
            model.key.weight[0, 2:4] = torch.tensor([1.0, -1.0])
            model.gate.weight[0, 0] = 1
            _, weights = model.encode(*batch([v, replace(v, events=())]))
            self.assertGreater(weights[0, 0, 0], 0)
            self.assertFalse(torch.equal(weights[0, 0], weights[0, 1]))
            self.assertTrue(torch.equal(weights[1, :, -1], torch.ones(2)))
            self.assertEqual(weights[1, :, :-1].count_nonzero(), 0)

    def test_early_address_can_change_a_choice_with_identical_recent_history(self):
        # Wiring test only. Hand-set keys distinguish where an early failure
        # occurred. The most recent 12 records and all outcome counts match.
        model = scripted()
        with torch.no_grad():
            model.query.bias[0] = 1.0
            model.key.weight[0, 2:4] = torch.tensor([1.0, -1.0])
            model.gate.weight[0, 0] = 8.0
            model.value.weight[0, 9] = 1.0
            model.head[0].weight[0, QUERY] = 1.0
            model.head[2].weight[2, 0] = 5.0

        def view(failed):
            records = tuple(
                Record(
                    i,
                    0,
                    int(i > 0),
                    True,
                    0.1,
                    0.4,
                    False,
                    i == failed,
                    -0.1 if i == failed else 0.0,
                )
                for i in range(64)
            )
            return View((0.0,) * QUERY, records, 64)

        left, right = view(0), view(1)
        self.assertEqual(left.rows("recent"), right.rows("recent"))

        def choice(v, mode):
            return choose_plan(model.scores(v, mode)[0], None, mode, 0, 0.002)[0]

        self.assertEqual((choice(left, "full"), choice(right, "full")), (2, 1))
        self.assertEqual(choice(left, "recent"), choice(right, "recent"))

    def test_margin_and_expired_plan(self):
        self.assertEqual(choose_plan([0.001, 0.0, 0.0], 1, "full", 0, 0.002), (1, None))
        self.assertEqual(choose_plan([0.003, 0.0, 0.0], 1, "full", 0, 0.002), (0, None))
        p = agent("commit")
        p.plan, p.base.base.t = (0, 2), 49
        self.assertEqual(act(p, replace(fixture(1)[0], t=49))[6], 0)
        self.assertIsNone(p.trace["prior"])

    def test_factual_targets_only_and_no_exam_data(self):
        with self.assertRaises(ValueError):
            collect(SEED, "test", 1, "A")
        p = Agent(*parent_args(SEED), mode="collect", rng=np.random.default_rng(42))
        tape = [replace(s, clean=None, role=None) for s in fixture(4)]
        offers, rewards = history(p, tape)
        data = list(examples(offers, rewards))
        self.assertEqual(len(data), 7)
        self.assertEqual(data[0].output, offers[0][2])
        self.assertEqual(data[1].output, 3 + 3 * offers[0][2] + offers[1][2])
        self.assertAlmostEqual(data[0].target, sum(rewards))
        self.assertAlmostEqual(data[1].target, sum(rewards[1:]))
        self.assertEqual(data[0].view.events, ())
        far = list(examples([(0, None, 1), (49, None, 2)], [1.0] * 50))
        self.assertEqual([x.target for x in far], [49.0, 1.0])
        model, curve = train(data, 8, epochs=1)
        twin, again = train(data, 8, epochs=1)
        self.assertEqual(curve, again)
        self.assertEqual(twin.export(), model.export())

    def test_double_switch_does_not_credit_an_expired_address(self):
        # Constant purchases of 0 miss the first change, even after returning to 0.
        path = [replace(s, role=int(8 <= s.t < 10)) for s in fixture(20)]
        stats, _ = measure(agent(), path, (0, 8, 10))
        self.assertTrue(stats["focused"])
        self.assertFalse(stats["double_cycle"])
        self.assertTrue(stats["return_e"])
        # An isolated activation of 0 for two steps cannot become a cycle,
        # even if many later purchases of 0 are made.
        path = [replace(s, role=int(s.t < 8 or s.t >= 10)) for s in fixture(20)]
        p = agent()
        forced = p.model.scores

        def switch(view, mode):
            values, weights = forced(view, mode)
            if view.t < 8:
                values[1], values[2] = 0.0, 1.0
            return values, weights

        p.model.scores = switch
        stats, _ = measure(p, path, (0, 8, 10))
        self.assertTrue(stats["focused"])
        self.assertFalse(stats["cycle"])

    def test_address_replay_changes_only_the_source(self):
        path = [replace(s, tie=1) for s in fixture(12)]
        stats, trace = measure(agent(), path, (1, 4, 8))
        replay = stats["same_cost_window"]
        self.assertEqual(replay["switched"], 12)
        self.assertAlmostEqual(replay["J"], 0.052)
        self.assertAlmostEqual(stats["J"], 0.152)
        self.assertTrue(all(r["channel"] == 0 and r["spent"] == 1 for r in trace))

    def test_forks_and_whole_accounting(self):
        stats, trace = measure(agent(), fixture(53), (1, 3, 4), diagnose=True)
        self.assertEqual(len(trace), 53)
        self.assertEqual(stats["spent"], 53)
        self.assertAlmostEqual(stats["J"], 0.152)
        self.assertEqual(stats["paid_fork"]["t"], 3)
        self.assertEqual(stats["paid_fork"]["future"], 48)
        self.assertAlmostEqual(stats["paid_fork"]["record_gain"], 0.0)
        self.assertAlmostEqual(stats["paid_fork"]["journal_gain"], 0.0)
        self.assertAlmostEqual(stats["paid_fork"]["purchase_gain"], -0.102)
        self.assertAlmostEqual(stats["revision_fork"]["gain"], -0.1)

    def test_end_to_end_on_synthetic_offers_only(self):
        # Exercise the actual CLI functions with six synthetic offers per tape.
        def fake(seed, split, i, name):
            bias = {"train": 0, "probe": 1, "old": 2, "current": 3, "test": 4}[split]
            return [
                replace(
                    q,
                    k=(q.k + bias) % 2,
                    gap=0.0001 * bias,
                    feedback=q.feedback + np.array([0.003 * bias, 0]),
                )
                for q in fixture(6)
            ]

        with TemporaryDirectory() as tmp, patch("learn.make_tape", fake), patch(
            "run.make_tape", fake
        ), patch("run.cuts", return_value=(1, 2, 4)), patch.object(
            original, "PATHS", ("S",)
        ):
            root = Path(tmp)
            path = root / "f.json"
            run.write(path, run.fit(SEED, 1))
            run.exam(path, root / "exam", 1)
            rows = json.loads((root / "exam" / "metrics.json").read_text())["rows"]
            self.assertEqual(len(rows), 8)
            for name in ("accept", "reset", "fixed", "reject"):
                item = run.transfer(path, name, 300000)
                self.assertLessEqual(item["charged_macs"], 300000)
                self.assertGreater(item["charged_macs"], 0)
                self.assertEqual(
                    Planner.restore(item["weights"]).head[0].out_features,
                    15 if name in ("accept", "reset") else 12,
                )


if __name__ == "__main__":
    unittest.main()
