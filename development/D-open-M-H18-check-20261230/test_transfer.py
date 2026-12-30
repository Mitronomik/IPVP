import unittest
from copy import deepcopy

import torch
from torch import nn

from transfer import PaidTrial, fixed_budget, minimum_budget


class TransferTest(unittest.TestCase):
    def setUp(self):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(42)
            self.parent = nn.Module()
            self.parent.encoder = nn.Linear(2, 4)
            self.parent.head = nn.Sequential(
                nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 12)
            )
        x = self.parent.encoder(torch.eye(2))
        self.train = (x, torch.tensor([1, 11]), torch.tensor([2.0, -2.0]))
        self.current = (x + 1, torch.tensor([0, 1]), torch.tensor([1.0, 1.0]))
        self.old = (x[:1] - 1, torch.tensor([11]), torch.tensor([-1.0]))
        # 3 validation rows, 2 training rows. Widths 3 and 6.
        self.validation = 3 * 16 * 9
        self.step = 2 * (2 * 4 + 3 * 12)
        self.budget = self.validation + self.step * (4 * 3 + 2 * 6)

    def trial(self, **kw):
        args = dict(
            parent=self.parent,
            train=self.train,
            current=self.current,
            old=self.old,
            budget_macs=self.budget,
        )
        return PaidTrial(**{**args, **kw})

    def test_bill_and_equal_training_cost(self):
        minimum = minimum_budget(self.parent, 2, 2, 1)
        self.assertEqual(minimum, self.validation + self.step * 9)
        with self.assertRaises(ValueError):
            self.trial(budget_macs=minimum - 1)
        small = self.trial(budget_macs=minimum).report
        self.assertEqual((small.fixed.steps, small.expanded.steps), (1, 1))
        r = self.trial(budget_macs=self.budget + 1).report
        self.assertEqual((r.fixed.steps, r.expanded.steps), (4, 2))
        self.assertEqual(r.fixed.macs, 3 * (4 * self.step + 3 * 16))
        self.assertEqual(r.charged_macs, self.budget)

    def test_fixed_uses_all_whole_steps_without_a_trial(self):
        state = deepcopy(self.parent.state_dict())
        cost = 3 * self.step
        model, bill = fixed_budget(self.parent, self.train, budget_macs=self.budget)
        self.assertEqual(bill, self.budget // cost * cost)
        self.assertEqual(model.head[0].out_features, 3)
        self.assertGreater(bill // cost, self.trial().report.fixed.steps)
        self.assertTrue(all(p.grad is None for p in self.parent.parameters()))
        for name, p in self.parent.named_parameters():
            self.assertTrue(torch.equal(p, state[name]))
        for a, b in zip(model.encoder.parameters(), self.parent.encoder.parameters()):
            self.assertTrue(torch.equal(a, b))
        repeat = self.parent
        for _ in range(bill // cost):
            repeat, paid = fixed_budget(repeat, self.train, budget_macs=cost)
            self.assertEqual(paid, cost)
        for a, b in zip(model.head.parameters(), repeat.head.parameters()):
            torch.testing.assert_close(a, b)

    def test_fixed_matches_trial_when_given_only_its_training_budget(self):
        score = self.trial().report.fixed
        model, _ = fixed_budget(
            self.parent, self.train, budget_macs=score.steps * self.step * 3
        )
        x, idx, y = self.current
        with torch.no_grad():
            pred = model.head(x)[torch.arange(len(idx)), idx]
            self.assertAlmostEqual(
                nn.functional.mse_loss(pred, y).item(), score.current_mse
            )

    def test_fixed_rejects_bad_inputs(self):
        x, idx, y = self.train
        for budget, lr, out in (
            (self.step * 3 - 1, 0.01, idx),
            (self.budget, 0, idx),
            (self.budget, float("nan"), idx),
            (self.budget, 0.01, idx + 1),
        ):
            with self.assertRaises(ValueError):
                fixed_budget(self.parent, (x, out, y), budget_macs=budget, lr=lr)

    def test_reset_and_accept_match_independent_updates(self):
        state = torch.get_rng_state()
        reset, bill = self.trial().resolve(self.parent, "reset")
        t = self.trial()
        trained, paid = t.resolve(self.parent, "accept")
        self.assertEqual(bill, paid)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(reset.head[0].out_features, 6)
        self.assertTrue(reset.head[0].weight[3:].count_nonzero())
        self.assertFalse(reset.head[2].weight[:, 3:].count_nonzero())
        x, idx, y = self.train
        torch.testing.assert_close(reset.head(x), self.parent.head(x))
        for _ in range(2):
            pred = reset.head(x.detach())[torch.arange(2), idx]
            grads = torch.autograd.grad(
                nn.functional.mse_loss(pred, y), tuple(reset.head.parameters())
            )
            with torch.no_grad():
                for p, g in zip(reset.head.parameters(), grads):
                    p.sub_(0.01 * g)
        for a, b in zip(trained.parameters(), reset.parameters()):
            torch.testing.assert_close(a, b)
        self.assertTrue(trained.head[2].weight[:, 3:].count_nonzero())
        self.assertFalse(trained.head[2].weight[0, 3:].count_nonzero())
        self.assertTrue(all(p.grad is None for p in self.parent.parameters()))
        for batch, mse in (
            (self.current, t.report.expanded.current_mse),
            (self.old, t.report.expanded.old_mse),
        ):
            features, indices, targets = batch
            with torch.no_grad():
                values = trained.head(features)[torch.arange(len(targets)), indices]
                self.assertAlmostEqual(
                    mse, nn.functional.mse_loss(values, targets).item()
                )

    def test_rejection_still_pays_and_closes(self):
        before = deepcopy(self.parent.state_dict())
        trial = self.trial()
        model, bill = trial.resolve(self.parent, "reject")
        self.assertEqual(bill, self.budget)
        for name, p in model.named_parameters():
            self.assertTrue(torch.equal(p, before[name]))
            self.assertTrue(torch.equal(self.parent.state_dict()[name], before[name]))
            self.assertIsNot(p, self.parent.get_parameter(name))
        with self.assertRaises(ValueError):
            trial.resolve(self.parent, "accept")

    def test_parent_binding_and_explicit_choice(self):
        t = self.trial()
        with self.assertRaises(ValueError):
            t.resolve(deepcopy(self.parent), "accept")
        with self.assertRaises(ValueError):
            t.resolve(self.parent, "auto")
        with torch.no_grad():
            self.parent.encoder.bias.add_(1)
        with self.assertRaises(ValueError):
            t.resolve(self.parent, "accept")

    def test_invalid_inputs(self):
        x, idx, y = self.train
        for bad in (
            (x, idx.float(), y),
            (x, idx + 1, y),
            (x, idx, y[:, None]),
            (x[:, :2], idx, y),
            (x, idx, y * float("nan")),
            self.old,
        ):
            with self.assertRaises(ValueError):
                self.trial(train=bad)


if __name__ == "__main__":
    unittest.main()
