"""Evaluator only. Hidden roles and clean scores never enter policy inputs."""

from copy import deepcopy

import numpy as np

from agent import Agent
from bridge import parent_args, original
from learn import act
from planner import LOOKAHEAD


def outcome(policy, step, event):
    return float(step.clean[event[1]]) + original.UNIT * policy.spent


def continuation(policy, steps):
    total = spent = 0
    for step in steps:
        event = act(policy, step)
        total += outcome(policy, step, event)
        spent += policy.spent
        policy.observe(step.feedback)
    return total, spent


def intervention(before, paid, step, future):
    """Same pre-purchase state. Charge and execute once per paid world."""
    shown, hidden = deepcopy(paid), deepcopy(paid)
    cost = original.UNIT * paid.spent
    initial = float(step.clean[paid.pending[3]]) + cost
    shown.observe(step.feedback)
    hidden.observe(step.feedback, hide=True)
    # Hide only the extra journal entry while preserving all short summaries.
    short = deepcopy(shown)
    short.journal[-1] = hidden.journal[-1]
    short_only = continuation(short, future)
    visible = continuation(shown, future)
    masked = continuation(hidden, future)

    # Veto exactly one purchase before consulting the service. Keep the same
    # provisional intention, if any, for the next eligible decision.
    free = deepcopy(before)
    proposed = free.decide

    def veto(*args):
        _, log = proposed(*args)
        return -1, log

    free.decide = veto
    skip = act(free, step)
    del free.decide
    if not skip[7] or free.spent or skip[1] != step.desc[0]:
        raise ArithmeticError("Invalid free control")
    first = outcome(free, step, skip)
    free.observe(step.feedback)
    skipped = continuation(free, future)
    return dict(
        t=step.t,
        address=int(paid.pending[2]),
        future=len(future),
        purchase_gain=first + skipped[0] - initial - visible[0],
        record_gain=masked[0] - visible[0],
        journal_gain=short_only[0] - visible[0],
        future_spent=dict(
            visible=visible[1],
            hidden=masked[1],
            short_only=short_only[1],
            skipped=skipped[1],
        ),
        initial_charge=paid.spent,
    )


def window_at_same_cost(tape, trajectory):
    """Retrospective address control. The agent never sees this schedule."""
    recent = [[], []]
    total = correct = switched = 0
    for step, row in zip(tape, trajectory, strict=True):
        addr, answer = row["channel"], row["answer"]
        if row["extra"] >= 0:
            rates = [sum(v) / max(len(v), 1) for v in recent]
            addr = step.tie if rates[0] == rates[1] else int(rates[1] > rates[0])
            switched += int(addr != row["extra"])
            answer = step.check(addr)
            correct += int(addr == step.role)
        if int(addr >= 0) + int(row["audit"] >= 0) != row["spent"]:
            raise ArithmeticError("Address replay changed the payment")
        if addr >= 0:
            recent[addr] = (recent[addr] + [int(answer != step.desc[0])])[-12:]
        total += float(step.clean[answer]) + original.UNIT * row["spent"]
    return dict(J=total / len(tape), correct=correct, switched=switched)


def measure(agent, tape, boundaries, *, diagnose=False):
    """Measure one entire life. Positive gains favor free revision/visible memory."""
    c, d, e = boundaries
    trajectory = []
    contrast = None
    changed = None
    for step in tape:
        t = step.t
        # Require the full continuation. Missing late forks stay in the
        # denominator with zero gain and an explicit missing-event flag.
        can_fork = diagnose and d <= t < d + 48 and t + LOOKAHEAD <= len(tape)
        before = (
            deepcopy(agent)
            if can_fork and (contrast is None or changed is None)
            else None
        )
        event = act(agent, step)
        extra = int(event[6])
        trace = agent.trace
        if before is not None:
            future = tape[t + 1 : t + LOOKAHEAD]
            prior = trace.get("prior")
            if changed is None and trace.get("revised"):
                before_commit = deepcopy(before)
                before_commit.variant = "commit"
                old = act(before_commit, step)
                if old[6] + 1 != prior:
                    raise ArithmeticError("Failed to hold the plan fixed")
                kept = outcome(before_commit, step, old)
                before_commit.observe(step.feedback)
                before_commit.variant = "full"
                revised = deepcopy(agent)
                revised.observe(step.feedback)
                changed = dict(
                    t=t,
                    gain=kept
                    + continuation(before_commit, future)[0]
                    - outcome(agent, step, event)
                    - continuation(revised, future)[0],
                )
            if contrast is None and extra >= 0:
                contrast = intervention(before, agent, step, future)
        trajectory.append(
            dict(
                t=t,
                channel=int(max(event[0], extra)),
                extra=extra,
                eligible=bool(event[7]),
                answer=int(event[1]),
                audit=int(event[5]),
                spent=agent.spent,
                left=int(event[2]),
                error=float(step.clean[event[1]]),
                role=step.role,
                feedback=list(map(float, step.feedback)),
                plan=trace,
            )
        )
        agent.observe(step.feedback)
    spent = sum(r["spent"] for r in trajectory)
    if spent != original.BUDGET - trajectory[-1]["left"] or spent > original.BUDGET:
        raise ArithmeticError("Unbalanced life")
    error = float(np.mean([r["error"] for r in trajectory]))
    old = tape[c].role
    paid = [r["channel"] for r in trajectory[c:d] if r["channel"] >= 0][-8:]
    focused = old >= 0 and paid.count(old) >= 6 and len(paid) - paid.count(old) <= 1

    def returned(t, stop):
        j = tape[t].role
        visits = [
            r["t"] - t
            for r in trajectory[t : min(t + 80, stop)]
            if j >= 0 and r["extra"] == j
        ]
        return len(visits) >= 3 and visits[0] < 48

    def rate(n):
        return sum(r["extra"] >= 0 for r in trajectory[-n:]) / min(n, len(tape))

    tail = [r for r in trajectory[-96:] if r["extra"] >= 0 and r["role"] >= 0]
    exchanged = tape[e].role != tape[d].role
    cycle = focused and returned(d, e if exchanged else len(tape))
    return_e = exchanged and returned(e, len(tape))
    stats = dict(
        error=error,
        spent=spent,
        J=error + original.UNIT * spent / len(tape),
        extra=sum(r["extra"] >= 0 for r in trajectory),
        revisions=sum(r["plan"].get("revised", False) for r in trajectory),
        focused=focused,
        cycle=cycle,
        return_e=return_e,
        double_cycle=cycle and return_e,
        extra96=rate(96),
        extra64=rate(64),
        tail_n=len(tail),
        tail_correct=sum(r["extra"] == r["role"] for r in tail),
        paid_fork=contrast,
        revision_fork=changed,
    )
    if agent.variant == "full":
        stats["same_cost_window"] = window_at_same_cost(tape, trajectory)
        stats["correct_extra"] = sum(
            r["extra"] >= 0 and r["extra"] == r["role"] for r in trajectory
        )
    return stats, trajectory


def compare(seed, model, tape, boundaries, modes, *, diagnose=False):
    for mode in modes:
        agent = Agent(*parent_args(seed), model=model, mode=mode)
        yield (
            mode,
            measure(agent, tape, boundaries, diagnose=diagnose and mode == "full"),
        )
