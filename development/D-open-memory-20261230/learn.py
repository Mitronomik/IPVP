"""Learn from single executed histories. No test loss or unbought replies."""

from dataclasses import dataclass

import numpy as np
import torch

from agent import Agent
from bridge import parent_args, original
from planner import LOOKAHEAD, Planner, View, batch
from simulator import make_tape
from transfer import PaidTrial


@dataclass(frozen=True)
class Example:
    view: View
    output: int
    target: float


def act(policy, step):
    if policy.base.base.t != step.t:
        raise ValueError("Wrong offer time")
    return policy.choose(step.desc, step.k, step.gap, step.check, step.audit, step.tie)[
        0
    ]


def history(policy, tape):
    """The majority recommendation is observable, as are both feedback losses."""
    offers, rewards = [], []
    for step in tape:
        event = act(policy, step)
        if event[7]:
            offers.append((step.t, policy.view, int(event[6]) + 1))
        f = step.feedback
        rewards.append(
            float(f[step.desc[0]] - f[event[1]] - original.UNIT * policy.spent)
        )
        policy.observe(f)
    return offers, rewards


def examples(offers, rewards):
    totals = np.r_[0.0, np.cumsum(rewards)]
    for i, (t, view, a) in enumerate(offers):
        end = min(t + LOOKAHEAD, len(rewards))
        yield Example(view, a, float(totals[end] - totals[t]))
        if i + 1 < len(offers):
            u, _, b = offers[i + 1]
            if u < end:
                # The second prediction is made before the first result.
                # Only a realized continuation supplies a training target.
                yield Example(view, 3 + 3 * a + b, float(totals[end] - totals[u]))


def collect(seed, split, count, scenarios):
    if split not in ("train", "current", "old", "probe"):
        raise ValueError("No learning from the exam")
    data = []
    for i in range(count):
        tape = make_tape(seed, split, i, scenarios[i % len(scenarios)])
        behavior = original.rng(
            3501, seed, ("train", "current", "old", "probe").index(split), i
        )
        agent = Agent(*parent_args(seed), mode="collect", rng=behavior)
        data.extend(examples(*history(agent, tape)))
    if not data:
        raise ValueError("No eligible observations")
    return data


def tensors(data):
    x = batch([v.view for v in data])
    col = torch.tensor([v.output for v in data], dtype=torch.long)
    y = torch.tensor([v.target for v in data], dtype=torch.float32)
    return x, col, y


def train(data, seed, epochs=8, size=128):
    if not data or epochs < 1 or size < 1:
        raise ValueError("Need training examples and positive epochs/batch size")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = Planner()
    rng = original.rng(3502, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    curve = []
    for _ in range(epochs):
        order = rng.permutation(len(data))
        total = 0.0
        for start in range(0, len(data), size):
            x, col, y = tensors([data[i] for i in order[start : start + size]])
            predicted = model(*x).gather(1, col[:, None]).flatten()
            loss = (predicted - y).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(y)
        curve.append(total / len(data))
    optimizer.zero_grad(set_to_none=True)
    return model.eval(), curve


@torch.no_grad()
def head_data(model, data):
    x, col, y = tensors(data)
    return model.encode(*x)[0], col, y


def probe(model, train_data, current, old, seed, budget_macs):
    batches = [head_data(model, d) for d in (train_data, current, old)]
    return PaidTrial(model, *batches, budget_macs=budget_macs, seed=seed)
