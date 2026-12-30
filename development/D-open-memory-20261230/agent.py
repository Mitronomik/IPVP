"""Drop-in Open 34 decisions, public feedback, live checkpoints and controls."""

from copy import deepcopy
from dataclasses import asdict

import numpy as np

from bridge import Live34, original
from planner import LOOKAHEAD, Planner, Record, View, choose_plan

MODES = ("full", "commit", "current", "blank", "shuffled", "recent")
BASELINES = ("search", "window")


class Agent(original.Explorer):
    """The inherited verifier alone calls the service and debits the budget."""

    def __init__(self, base, net, search, model=None, mode="search", rng=None):
        if mode not in MODES + BASELINES + ("collect",):
            raise ValueError(mode)
        if mode in MODES and model is None:
            raise ValueError("A trained planner is required")
        if mode == "collect" and rng is None:
            raise ValueError("Need a separate behavior stream")
        super().__init__("window" if mode == "window" else "search", base, net, search)
        self.variant = mode
        self.model = model
        self.rng = rng
        self.journal = []
        self.plan = None  # (origin time, proposed action ID)
        self.view = None
        self.trace = {}

    def choose(self, desc, k, gap, check, audit, tie, oracle=None):
        if oracle is not None:
            raise ValueError("No oracle in Open-M")
        if self.pending is not None:
            raise RuntimeError("feedback pending")
        self.view, self.trace = None, {}
        self.gap = float(gap)
        self.start_left = self.base.base.left
        event, log = super().choose(desc, k, gap, check, audit, tie)
        self.spent = self.start_left - event[2]
        if (
            self.spent != int(max(event[0], event[6]) >= 0) + int(event[5] >= 0)
            or event[2] < 0
        ):
            raise ArithmeticError("Inconsistent payment")
        return event, log

    def decide(self, k, gap, cost, tie, oracle):
        ref, log = super().decide(k, gap, cost, tie, None)
        if self.variant in BASELINES:
            return ref, log
        b = self.base.base
        q = (
            *self.memory.err[k],
            k,
            gap,
            cost,
            b.left / original.BUDGET,
            (original.N - b.t) / original.N,
            *self.detail,
            self.sample.age[0] / 48,
            self.sample.age[1] / 48,
        )
        self.view = View(tuple(map(float, q)), tuple(self.journal), b.t)
        if self.variant == "collect":
            # Exploration is confined to training. Each call observes at most
            # one paid result, regardless of which actions were feasible.
            action = int(self.rng.choice(3, p=[0.6, 0.2, 0.2]))
            return action - 1, log
        scores, weights = self.model.scores(self.view, self.variant)
        prior = None
        if self.plan is not None and b.t - self.plan[0] < LOOKAHEAD:
            prior = self.plan[1]
        action, second = choose_plan(scores, prior, self.variant, tie, original.UNIT)
        # A proposal is never a reservation. Ignore an infeasible next action.
        if b.left == int(action != 0) or b.t + 1 == original.N:
            second = None
        self.plan = None if second is None else (b.t, second)
        self.trace = dict(
            parent=int(ref),
            prior=prior,
            action=action,
            next=second,
            revised=prior is not None and prior != action,
            scores=scores,
            weights=weights,
        )
        return action - 1, log

    def observe(self, loss, hide=False):
        if self.pending is None:
            raise RuntimeError("choose first")
        if np.shape(loss) != (2,) or not np.isfinite(loss).all():
            raise ValueError("Two finite observed losses required")
        k, m, j, answer = self.pending
        t = self.base.base.t
        risk = float(self.memory.err[k, 0])
        extra = self.base.pending[0] < 0 and j >= 0
        super().observe(loss, hide=hide)
        if j >= 0:
            if hide:
                # The inherited hide=True treats an answer as a skip. Restore
                # only metadata. No replacement bit even in the short window.
                self.sample.age[j] = 0
                self.sample.last = j
                self.memory.s[[k, 2], j, 3] = 0.0
            observed = int(loss[1] < loss[0])
            self.journal.append(
                Record(
                    int(t),
                    int(k),
                    int(j),
                    bool(extra),
                    self.gap,
                    risk,
                    bool(m != observed),
                    None if hide else bool(answer != observed),
                    None
                    if hide
                    else float(loss[m] - loss[answer] - original.UNIT * self.spent),
                )
            )


class Live(Live34):
    """Same select/observe API as memory34.Memory, defaulting to v0.25."""

    @classmethod
    def attach(cls, parent, model=None, mode="search"):
        if mode == "collect" or parent.policy.pending is not None:
            raise ValueError("Attach only between decisions in evaluation mode")
        parent = deepcopy(parent)
        live = cls(parent.parent, parent.policy.net, parent.policy.w)
        old = parent.policy
        live.policy = Agent(old.base, old.net, old.w, deepcopy(model), mode)
        live.policy.sample, live.policy.memory, live.policy.prev = (
            old.sample,
            old.memory,
            old.prev,
        )
        return live

    @classmethod
    def fresh(cls, seed, words, model=None, mode="search"):
        return cls.attach(Live34.fresh(seed, words), model, mode)

    @classmethod
    def saved(cls, model=None, mode="search"):
        return cls.attach(Live34.saved(), model, mode)

    def select(self, *args, **kwargs):
        graph, info = super().select(*args, **kwargs)
        info["plan"] = self.policy.trace
        return graph, info

    def state(self):
        p = self.policy
        return dict(
            version="Open-M1",
            baseline=super().state(),
            variant=p.variant,
            model=p.model.export() if p.model is not None else None,
            plan=list(p.plan) if p.plan is not None else None,
            journal=[asdict(x) for x in p.journal],
        )

    @classmethod
    def load(cls, state):
        if state.get("version") != "Open-M1":
            raise ValueError("Wrong checkpoint version")
        model = Planner.restore(state["model"]) if state["model"] is not None else None
        live = cls.attach(Live34.load(state["baseline"]), model, state["variant"])
        p = live.policy
        b = p.base.base
        if state["plan"] is not None:
            t, a = state["plan"]
            if not (
                type(t) is int and 0 <= t < b.t and type(a) is int and a in range(3)
            ):
                raise ValueError("Invalid pending plan")
            p.plan = (t, a)
        last = -1
        for raw in state["journal"]:
            e = Record(**raw)
            if not (
                type(e.step) is int
                and last < e.step < b.t
                and e.context in (0, 1)
                and e.address in (0, 1)
                and type(e.extra) is bool
                and type(e.majority_error) is bool
                and 0 <= e.risk <= 1
                and e.gap >= 0
                and (
                    (e.answer_error is None and e.gain is None)
                    or (type(e.answer_error) is bool and e.gain is not None)
                )
                and np.isfinite(e.row(b.t)).all()
            ):
                raise ValueError("Invalid journal")
            p.journal.append(e)
            last = e.step
        if len(p.journal) > original.BUDGET - b.left:
            raise ValueError("Unpaid records")
        return live
