"""Private simulator and evaluator. No phase/target labels enter Agent."""

import numpy as np
from agent22 import Agent, METHODS, N, rng
from address21 import Memory, problem

SEEDS = (1710001, 1720001, 1730001)
PATHS = ("ABAB", "ABCB", "ABBB", "AAAA")
FORKS = (("ABAB", 2), ("ABAB", 3), ("ABCB", 3))
FIELDS = (
    "first",
    "probe",
    "map",
    "alarm",
    "estimate",
    "obs_first",
    "obs_probe",
    "hit",
    "mse",
)
LIMIT = 24


def schedule(seed):
    r = rng(seed, 702)
    cuts = np.r_[
        0,
        np.cumsum(
            [
                r.integers(low, low + width + 1)
                for low, width in ((60, 20), (240, 40), (180, 40), (100, 40))
            ]
        ),
    ]
    layouts = [np.arange(N)]
    while len(layouts) < 3:
        p = r.permutation(N)
        if all(np.all(p != a) for a in layouts):
            layouts.append(p)
    return cuts, np.stack(layouts)


class Task:
    def __init__(self, seed, t, words):
        self.key, self.x, self.target, self.y, self.window, self.query, self.base = (
            problem(seed, t, words)
        )
        self.random = rng(seed, 703, t).random(2)
        self.cache = {}

    def read(self, index):
        if index not in self.cache:
            options = [((index, h),) for h in range(4)]
            val, _ = self.window.scores(options)
            g = self.window.fit(options[int(val.argmin())])
            observed = float(np.mean((g.predict(self.x[48:64]) - self.y[48:]) ** 2))
            clean = float(np.mean((g.predict(self.x[64:]) - self.target[64:]) ** 2))
            self.cache[index] = observed, clean
        return self.cache[index]

    def step(self, agent, layout):
        decision = agent.choose(self.query, *self.random)
        first, probe = layout[list(decision[:2])]
        first_err, clean = self.read(first)
        probe_err, _ = self.read(probe)
        agent.observe([first_err, probe_err], self.base)
        return [*decision, first_err, probe_err, first == self.key, clean]


def frozen(agent, cuts):
    state = agent.state()
    selected = [j for j, t in enumerate(agent.born) if cuts[1] < t <= cuts[2]]
    clones = [Agent.load(state) for _ in range(3)]
    clones[0].freeze()
    clones[1].freeze(set(range(len(agent.maps))) - {agent.active})
    clones[2].freeze(selected)
    return clones


def life(seed, words):
    cuts, layouts = schedule(seed)
    n = int(cuts[-1])
    agents = [[Agent(seed, k) for k in METHODS] for _ in PATHS]
    rows = np.empty((len(PATHS), n, len(METHODS), len(FIELDS)))
    diagnostic = np.empty((len(FORKS), LIMIT, 3, len(FIELDS)))
    observed = []
    weights = []
    tests = {}
    out = {}
    for t in range(n):
        phase = int(np.searchsorted(cuts, t, side="right") - 1)
        task = Task(seed, t, words)
        observed.append([task.key, task.query, task.base, *task.random])
        for r, (name, stage) in enumerate(FORKS):
            a = agents[PATHS.index(name)][0]
            offset = t - cuts[stage]
            if offset == 0:
                tests[r] = frozen(a, cuts)
                out[f"prior{r}"] = np.stack(a.maps)
                out[f"judge{r}"] = a.judge.w.copy()
            if 0 <= offset < LIMIT:
                for j, clone in enumerate(tests[r]):
                    diagnostic[r, offset, j] = task.step(
                        clone, layouts["ABC".index(name[stage])]
                    )
                    if offset == LIMIT - 1:
                        np.testing.assert_array_equal(clone.maps, out[f"prior{r}"])
                        np.testing.assert_array_equal(clone.judge.w, out[f"judge{r}"])
        for i, path in enumerate(PATHS):
            layout = layouts["ABC".index(path[phase])]
            for j, a in enumerate(agents[i]):
                rows[i, t, j] = task.step(a, layout)
        if (t + 1) % 40 == 0:
            weights.append(np.stack([group[0].judge.w for group in agents]))
    for i, group in enumerate(agents):
        for j, a in enumerate(group):
            out[f"maps{i}_{j}"] = np.stack(a.maps)
            out[f"birth{i}_{j}"] = np.asarray(a.born)
            if j in (0, 2):
                out[f"w{i}_{j}"] = a.judge.w
                out[f"p{i}_{j}"] = a.judge.p
    out.update(
        rows=rows,
        diagnostic=diagnostic,
        observed=np.asarray(observed),
        layouts=layouts,
        cuts=cuts,
        hidden=agents[0][0].judge.hidden,
        checkpoints=np.stack(weights),
    )
    return out


def library(s, i):
    return Memory.saved(s - 200000, i).words[:N]
