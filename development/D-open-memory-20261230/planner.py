"""Two address queries, a learned read/forget gate, and a two-decision plan."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

# No world IDs, correct answers, unobserved votes or test scores.
QUERY = 15
EVENT = 11
READ = 8
ACTIONS = 3  # skip, address 0, address 1
LOOKAHEAD = 49


@dataclass(frozen=True)
class Record:
    step: int
    context: int
    address: int
    extra: bool
    gap: float
    risk: float
    majority_error: bool
    # None denotes a paid observation with its contents masked.
    answer_error: bool | None
    gain: float | None

    def row(self, t):
        if not 0 <= self.step < t:
            raise ValueError("Only completed observations can be read")
        return (
            (t - self.step) / 320,
            self.context,
            self.address == 0,
            self.address == 1,
            self.extra,
            self.gap,
            self.risk,
            self.majority_error,
            self.answer_error is not None,
            self.answer_error or False,
            self.gain or 0.0,
        )


@dataclass(frozen=True)
class View:
    query: tuple
    events: tuple[Record, ...]
    t: int

    def rows(self, mode):
        if mode == "blank":
            return []
        rows = [e.row(self.t) for e in self.events]
        if mode == "recent":
            rows = rows[-12:]
        if mode == "shuffled" and len(rows) > 1:
            # Rotate observed outcomes, keeping payments, times, addresses and
            # availability fixed. No draws from future or another trajectory.
            ids = [i for i, r in enumerate(rows) if r[8]]
            values = [rows[i][9:] for i in ids]
            for i, v in zip(ids, values[1:] + values[:1], strict=True):
                rows[i] = rows[i][:9] + v
        return rows


def batch(views, mode="full"):
    if not views:
        raise ValueError("Empty minibatch")
    rows = [v.rows(mode) for v in views]
    width = max(1, max(map(len, rows)))
    x = np.zeros((len(rows), width, EVENT), np.float32)
    present = np.zeros((len(rows), width), bool)
    for i, row in enumerate(rows):
        if row:
            x[i, : len(row)] = row
            present[i, : len(row)] = True
    q = torch.tensor([v.query for v in views], dtype=torch.float32)
    return q, torch.from_numpy(x), torch.from_numpy(present)


class Planner(nn.Module):
    """Outputs in observed loss units. A null slot allows ignoring all events."""

    def __init__(self, width=12):
        super().__init__()
        self.query = nn.Linear(QUERY, 2 * READ)
        self.key = nn.Linear(EVENT, READ)
        self.value = nn.Linear(EVENT, READ)
        self.gate = nn.Linear(READ, 1)
        self.head = nn.Sequential(
            nn.Linear(QUERY + 2 * READ, width), nn.Tanh(), nn.Linear(width, 12)
        )

    def encode(self, q, rows, present):
        queries = self.query(q).reshape(len(q), 2, 1, READ)
        keys = self.key(rows).unsqueeze(1)
        # Each query can downweight a different subset of the WHOLE history.
        logits = self.gate(torch.tanh(queries + keys)).squeeze(-1)
        logits = logits.masked_fill(~present[:, None, :], -torch.inf)
        null = logits.new_zeros((len(q), 2, 1))
        weights = torch.cat((logits, null), dim=-1).softmax(-1)
        reads = weights[:, :, :-1] @ torch.tanh(self.value(rows))
        return torch.cat((q, reads.flatten(1)), dim=1), weights

    def forward(self, q, rows, present):
        return self.head(self.encode(q, rows, present)[0])

    @torch.no_grad()
    def scores(self, view, mode):
        x, weights = self.encode(*batch([view], mode))
        out = self.head(x)[0]
        if not torch.isfinite(out).all():
            raise ArithmeticError("Nonfinite action values")
        return out.tolist(), weights[0].tolist()

    def export(self):
        return {key: v.detach().tolist() for key, v in self.state_dict().items()}

    @classmethod
    def restore(cls, state):
        weights = {k: torch.tensor(v, dtype=torch.float32) for k, v in state.items()}
        if not all(torch.isfinite(v).all() for v in weights.values()):
            raise ValueError("Nonfinite parameters")
        width = weights["head.0.weight"].shape[0]
        if width < 1:
            raise ValueError("Invalid head width")
        with torch.random.fork_rng(devices=[]):
            model = cls(width)
        model.load_state_dict(weights, strict=True)
        return model.eval()


def best(values, tie):
    """Return an action ID. Prefer free abstention on equal value."""
    if max(values[1:]) <= values[0]:
        return 0
    return 1 + (tie if values[1] == values[2] else int(values[2] > values[1]))


def choose_plan(scores, previous, mode, tie, margin):
    """Reconsider an open plan once, then start a fresh pair at the next offer."""
    action = best(scores[:3], tie)
    if previous is None:
        row = 3 + ACTIONS * action
        return action, best(scores[row : row + 3], tie)
    if mode == "commit" or (
        mode != "current" and scores[action] - scores[previous] <= margin
    ):
        action = previous
    return action, None
