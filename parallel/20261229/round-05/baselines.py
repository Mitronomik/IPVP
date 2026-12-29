"""Two registered paid-feedback heuristics. Neither receives the latent role."""
import numpy as np


class LastTwelve:
    def __init__(self, size):
        self.rows = np.arange(size)
        self.action = np.full((size, 12), -1, np.int8)
        self.outcome = np.zeros_like(self.action)
        self.pointer = np.zeros(size, int)

    def choose(self, tie):
        # Laplace smoothing. Compare rational scores exactly, including ties.
        a = self.action == 0
        b = self.action == 1
        left = (1 + (a*self.outcome).sum(1)) * (2+b.sum(1))
        right = (1 + (b*self.outcome).sum(1)) * (2+a.sum(1))
        return np.where(left == right, tie, left < right).astype(np.int8)

    def record(self, action, outcome):
        rows = self.rows[action >= 0]
        self.action[rows, self.pointer[rows]] = action[rows]
        self.outcome[rows, self.pointer[rows]] = outcome[rows]
        self.pointer[rows] = (1+self.pointer[rows]) % 12


def simulate(buy, independent_address, I, C, L, truth, ties, compare_to_memory):
    """External environment maps an already committed action to a single bit."""
    n, steps = buy.shape
    memory = LastTwelve(n)
    actions = np.full_like(buy, -1, dtype=np.int8)
    for t in range(steps):
        choice = np.where(buy[:, t], memory.choose(ties[:, t]), -1)
        actions[:, t] = choice
        q = np.flatnonzero(choice != -1)
        observed = np.where(choice[q] == independent_address[q, t], I[q, t], C[q, t])
        outcome = np.zeros(n, dtype=np.int8)
        if compare_to_memory:
            outcome[q] = observed != L[q, t]
        else:
            outcome[q] = observed == truth[q, t]
        memory.record(choice, outcome)
    return actions


def both(seed, buy, address, I, C, L, truth):
    assert buy.shape == (48, 192)
    ties = np.random.default_rng([seed, 5105]).integers(2, size=(48, 192), dtype=np.int8)
    return np.stack([simulate(buy, address, I, C, L, truth, ties, criterion)
                     for criterion in (False, True)])
