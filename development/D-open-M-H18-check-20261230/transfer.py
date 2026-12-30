"""Explicit H17-style head trial. No automatic purchase or growth.

Each batch is (detached features, executed output indices, observed targets).
The bill covers dense matrix products in both heads, excluding upstream
feature extraction, elementwise operations and all subsequent work.
"""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn


@dataclass(frozen=True)
class Score:
    width: int
    steps: int
    current_mse: float
    old_mse: float
    macs: int


@dataclass(frozen=True)
class Report:
    fixed: Score
    expanded: Score

    @property
    def charged_macs(self):
        return self.fixed.macs + self.expanded.macs


def _dimensions(parent):
    head = getattr(parent, "head", None)
    if not (
        isinstance(head, nn.Sequential)
        and len(head) == 3
        and isinstance(head[0], nn.Linear)
        and isinstance(head[1], nn.Tanh)
        and isinstance(head[2], nn.Linear)
        and head[2].out_features == 12
        and head[0].out_features == head[2].in_features > 0
        and head[0].in_features > 0
    ):
        raise ValueError("Expected Linear(d,w), Tanh, Linear(w,12)")
    if any(
        p.device.type != "cpu"
        or p.dtype != torch.float32
        or not torch.isfinite(p).all()
        for p in head.parameters()
    ):
        raise ValueError("Expected a finite float32 CPU head")
    return head[0].in_features, head[0].out_features


def _batch(data, d):
    x, output, target = data
    if not all(isinstance(t, torch.Tensor) and t.device.type == "cpu" for t in data):
        raise ValueError("Expected three CPU tensors")
    if not (
        x.ndim == 2
        and x.shape[1] == d
        and len(x) > 0
        and output.shape == target.shape == (len(x),)
        and x.dtype == target.dtype == torch.float32
        and output.dtype
        in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
        and ((output >= 0) & (output < 12)).all()
        and torch.isfinite(x).all()
        and torch.isfinite(target).all()
    ):
        raise ValueError(
            "Expected finite x[N,d], output[N] in 0..11 and finite target[N]"
        )
    return x.detach(), output.long(), target.detach()


def _costs(d, n, current, old):
    # Per hidden unit. Backward computes both weight gradients and one
    # hidden gradient. The detached feature matrix needs no gradient.
    return n * (2 * d + 3 * 12), (current + old) * (d + 12)


def minimum_budget(parent, train_count, current_count, old_count):
    """Cost of one update and both validations for each copy."""
    d, w = _dimensions(parent)
    if any(
        type(n) is not int or n <= 0 for n in (train_count, current_count, old_count)
    ):
        raise ValueError("Expected positive batch sizes")
    return (2 * w + 3) * sum(_costs(d, train_count, current_count, old_count))


@torch.no_grad()
def _expand(head, seed):
    first, _, last = head
    w = first.out_features
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        a = nn.Linear(
            first.in_features,
            w + 3,
            bias=first.bias is not None,
            device="cpu",
            dtype=torch.float32,
        )
        b = nn.Linear(
            w + 3, 12, bias=last.bias is not None, device="cpu", dtype=torch.float32
        )
    a.weight[:w].copy_(first.weight)
    b.weight[:, :w].copy_(last.weight)
    b.weight[:, w:].zero_()
    if first.bias is not None:
        a.bias[:w].copy_(first.bias)
    if last.bias is not None:
        b.bias.copy_(last.bias)
    return nn.Sequential(a, nn.Tanh(), b).train(head.training)


def _mse(head, batch):
    x, output, target = batch
    predicted = head(x).gather(1, output[:, None]).squeeze(1)
    return (predicted - target).square().mean()


@torch.enable_grad()
def _update(head, train, steps, lr):
    if type(lr) not in (int, float) or not isfinite(lr) or lr <= 0:
        raise ValueError("Expected positive finite learning rate")
    head.requires_grad_(True)
    for _ in range(steps):
        head.zero_grad(set_to_none=True)
        _mse(head, train).backward()
        with torch.no_grad():
            for p in head.parameters():
                p.add_(p.grad, alpha=-lr)
    head.zero_grad(set_to_none=True)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ArithmeticError("Nonfinite head")


def fixed_budget(parent, train, *, budget_macs, lr=0.01):
    """Spend the same ceiling on fixed-width updates alone, without a trial."""
    d, w = _dimensions(parent)
    train = _batch(train, d)
    step = w * _costs(d, len(train[0]), 0, 0)[0]
    if type(budget_macs) is not int or budget_macs < step:
        raise ValueError("Budget must cover at least one fixed-width update")
    steps = budget_macs // step
    model = deepcopy(parent)
    _update(model.head, train, steps, lr)
    return model, steps * step


class PaidTrial:
    def __init__(self, parent, train, current, old, *, budget_macs, lr=0.01, seed=0):
        d, w = _dimensions(parent)
        train, current, old = (_batch(b, d) for b in (train, current, old))
        for left, right in ((train, current), (train, old), (current, old)):
            if all(torch.equal(a, b) for a, b in zip(left, right)):
                raise ValueError("Training, current and old batches must be distinct")
        if type(seed) is not int:
            raise ValueError("Expected integer seed")
        step, check = _costs(d, len(train[0]), len(current[0]), len(old[0]))
        if type(budget_macs) is not int or budget_macs < (step + check) * (2 * w + 3):
            raise ValueError("Budget must cover both heads and both validations")

        # Reserve validation first. Match training MACs to the nearest
        # affordable whole step of the smaller head. Do not bill unused MACs.
        available = budget_macs - check * (2 * w + 3)
        grown_steps = max(1, available // (2 * (w + 3) * step))
        grown_cost = grown_steps * (w + 3) * step
        fixed_steps = min(
            (available - grown_cost) // (w * step),
            (grown_cost + w * step // 2) // (w * step),
        )

        def fit(head, steps):
            _update(head, train, steps, lr)
            with torch.no_grad():
                now, past = float(_mse(head, current)), float(_mse(head, old))
            if not (isfinite(now) and isfinite(past)):
                raise ArithmeticError("Nonfinite trial")
            width = head[0].out_features
            return Score(width, steps, now, past, width * (steps * step + check))

        self._parent = parent
        self._state = deepcopy(parent.state_dict())
        self._initial = _expand(parent.head, seed)
        self._trained = deepcopy(self._initial)
        self.report = Report(
            fit(deepcopy(parent.head), fixed_steps), fit(self._trained, grown_steps)
        )

    def resolve(self, parent, decision):
        """Return (independent model, charged MACs) exactly once, including rejection."""
        if self._parent is None or parent is not self._parent:
            raise ValueError("Spent trial or wrong parent")
        state = parent.state_dict()
        if state.keys() != self._state.keys() or any(
            not torch.equal(t, self._state[k]) for k, t in state.items()
        ):
            raise ValueError("Parent changed since trial")
        if decision not in ("accept", "reject", "reset"):
            raise ValueError("Choose accept, reject or reset explicitly")
        model = deepcopy(parent)
        if decision != "reject":
            model.head = self._trained if decision == "accept" else self._initial
        self._parent = self._state = self._initial = self._trained = None
        return model, self.report.charged_macs
