"""Compatibility checks on two archived Open 34 decisions, with no training."""

import json
import unittest

import numpy as np
import torch

from agent import Live
from bridge import Live34, PARENT, original
from planner import Planner, Record
from agent29 import Task
from trials30 import messages


class LiveTests(unittest.TestCase):
    def archived_step(self, agent, z, t):
        seed = original.JOBS[0]
        words = z["words"].tolist()
        task = Task(seed, t, words)
        layout = z["layouts"][z["plan"][t]]
        tape = z["tapes"][2, t]
        rows = z["rows"][t].copy()
        rows[:, 0] ^= tape[0]
        calls = []

        def check(j, first, second):
            calls.append(j)
            return int(tape[1 + j])

        graph, info = agent.select(
            task.x[:48],
            task.y[:48],
            lambda j: words[layout[j]],
            rows,
            int(z["contexts"][2, t]),
            check,
            lambda j: int(tape[3 + j]),
            int(z["tie"][t]),
        )
        with self.assertRaises(RuntimeError):
            agent.state()
        event = z["events"][2, t, 0]
        self.assertEqual(calls, [event[6]])  # Both fixture steps paid for one extra.
        self.assertEqual((info["answer"], info["left"]), (event[1], event[2]))

        # Reconstruct the archived observation only after select has returned.
        r = original.rng(seed, 333, t)
        r.integers(2, size=3)
        r.random(3)
        messages(r, 0, (5, 5))
        target = agent.parent.router.pending[0][z["target"][t]]
        x = task.x[48:64]
        transfer = target.predict(x) + r.normal(0, 0.06, (16, 2))
        loss = agent.observe(x, task.y[48:], transfer)
        np.testing.assert_allclose(loss, z["cache"][t, :2], atol=1e-13)
        return info, graph.predict(task.x[64:]), loss

    def test_archived_pair_and_independent_forks(self):
        parent = Live34.saved()
        branch, sibling = Live.attach(parent), Live.attach(parent)
        initial = sibling.state()
        self.assertEqual(initial, Live.saved().state())
        path = PARENT / "raw" / f"life{original.JOBS[0]}.npz"
        with np.load(path, allow_pickle=False) as z:
            for t in (144, 145):
                before = parent.state()
                info, prediction, loss = self.archived_step(branch, z, t)
                self.assertEqual(parent.state(), before)
                self.assertEqual(sibling.state(), initial)
                ref, expected, feedback = self.archived_step(parent, z, t)
                self.assertEqual(info.pop("plan"), {})
                np.testing.assert_equal(info, ref)
                np.testing.assert_array_equal(prediction, expected)
                np.testing.assert_array_equal(loss, feedback)
                state = branch.state()
                self.assertEqual(state["baseline"], parent.state())
                branch = Live.load(json.loads(json.dumps(state, allow_nan=False)))
                self.assertEqual(branch.state(), state)

    def test_planner_checkpoint_and_invalid_journal(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(17)
            model = Planner()
        branch = Live.saved(model, "full")
        self.assertIsNot(branch.policy.model, model)
        branch.policy.plan = (142, 0)
        branch.policy.journal.append(
            Record(141, 0, 0, True, 0.1, 0.2, False, None, None)
        )
        state = json.loads(json.dumps(branch.state(), allow_nan=False))
        self.assertEqual(Live.load(state).state(), state)
        row = state["journal"][0]
        for change in (dict(step=144), dict(address=2), dict(gain=0.1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Live.load({**state, "journal": [{**row, **change}]})
        with self.assertRaises(ValueError):
            Live.load({**state, "journal": [row, row]})


if __name__ == "__main__":
    unittest.main()
