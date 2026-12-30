"""14A/B. The evaluator alone sees the task laws and all independent exam targets."""

import numpy as np
from agent14 import Agent, Skill, POLICIES, loss, rng, new_block, compress
from lab10 import unit, orthogonal

SEEDS = (910001, 920001, 930001)
FIELDS = (
    "size",
    "created",
    "merge_trial",
    "merged",
    "options",
    "modules",
    "cost",
    "pre",
    "post",
    "final",
    "base",
)


def schedule(seed):
    r = rng(seed, 164)
    first = [(i,) for i in range(3) for _ in range(2)] + [()]
    later = [(i,) for i in range(3)] + [(0, 1), (0, 2), (1, 2)]
    r.shuffle(first)
    r.shuffle(later)
    return first + later + [(0, 1)]


def draw(seed, t, laws, diag=False, novel=False):
    r = rng(seed, 165, t, int(diag))
    n = 32 if diag else 48
    x = unit(r.normal(size=(n + 128, 4)))
    y = x @ r.normal(0, 0.5, (4, 2))
    parts = []
    for i in laws:
        z = x @ orthogonal(rng(seed, 166, i), 4)
        parts.append(2.2 * (z[:, :2] * z[:, 2:]) @ orthogonal(r, 2))
    if novel:
        y += np.tanh(3 * parts[0] * parts[1])
    else:
        for value in parts:
            y += value
    y[:n] += r.normal(0, 0.06, (n, 2))
    return (x[:n], y[:n]), (x[n:], y[n:])


def command(seed, t):
    return int(seed) * 100 + t


def grade(skill, bank, exam, off=None):
    return loss(skill.predict(exam[0], bank, off), exam[1])


def diagnostic(seed, t, w):
    err = []
    for k in range(3):
        data, exam = draw(seed, t, (k,), diag=True)
        other = Skill.fitted(*data, (0,), {0: w})
        err.append(grade(other, {0: w}, exam))
    return err


def pad(arr, n):
    return np.pad(np.ravel(arr), (0, n - np.size(arr)), constant_values=np.nan)


def run_policy(seed, p, data, exams, laws):
    a = Agent(seed, p)
    rows = []
    events = []
    for t, (xy, exam) in enumerate(zip(data, exams)):
        previous = list(a.skills)
        result = a.observe(*xy, command(seed, t))
        s = result["skill"]
        prior = result["before"]
        m = result["merge"]
        log = a.history[-1]
        rows.append(
            [
                len(s.ids),
                log["created"],
                m is not None,
                bool(m and m["accept"]),
                log["options"],
                len(a.bank),
                log["cost"],
                grade(s, prior, exam),
                grade(a.skills[t], a.bank, exam),
                0.0,
                grade(Skill.fitted(*xy, (), {}), {}, exam),
            ]
        )
        if p == "agent":
            off = [grade(s, prior, exam, i) for i in s.ids]
            spec = (
                diagnostic(seed, t, result["fresh"])
                if log["created"] and len(laws[t]) == 1
                else [np.nan] * 3
            )
            event = dict(
                route=pad(np.array(s.ids, dtype=float), 2),
                off=pad(off, 2),
                spec=spec,
                fresh=result["fresh"],
                trace=result["curve"],
                head=pad(s.c, 24),
                decisions=pad(result["validation"], 107),
            )
            if m:
                deltas = [
                    grade(m["skills"][j], m["bank"], exams[j])
                    - grade(a0, prior, exams[j])
                    for j, a0 in enumerate(previous + [s])
                    if j in m["affected"]
                ]
                event.update(
                    merge_ids=m["pair"] + [m["out"]],
                    merged_w=m["bank"][m["out"]],
                    merge_curve=m["curve"],
                    affected=pad(np.array(m["affected"], float), 14),
                    merge_val=pad(m["delta"], 14),
                    merge_exam=pad(deltas, 14),
                )
            else:
                for k, shape in (
                    ("merge_ids", 3),
                    ("merged_w", (8, 4)),
                    ("merge_curve", 24),
                    ("affected", 14),
                    ("merge_val", 14),
                    ("merge_exam", 14),
                ):
                    event[k] = np.full(shape, np.nan)
            events.append(event)
    for i, s in enumerate(a.skills):
        rows[i][9] = grade(s, a.bank, exams[i])
        if p == "agent":
            events[i].update(
                final_head=pad(s.c, 24), final_route=pad(np.array(s.ids, float), 2)
            )
    return np.array(rows), events


def life(seed):
    laws = schedule(seed)
    data, exams = zip(*(draw(seed, t, k, novel=t == 13) for t, k in enumerate(laws)))
    paths = [run_policy(seed, p, data, exams, laws) for p in POLICIES]
    events = paths[0][1]
    result = dict(
        rows=np.stack([path[0] for path in paths]),
        laws=np.array([[*k, *([-1] * (2 - len(k)))] for k in laws], dtype=np.int8),
    )
    result.update({k: np.stack([v[k] for v in events]) for k in events[0]})
    return result


def pair(seed, different):
    skills = []
    bank = {}
    exams = []
    curves = []
    for i, k in enumerate((0, int(different))):
        xy, exam = draw(seed, i, (k,))
        bank[i], curve = new_block(*xy, command(seed, i))
        skills.append(Skill.fitted(*xy, (i,), bank))
        exams.append(exam)
        curves.append(curve)
    q = compress(bank, skills, 0, 1, 2)
    old = [grade(s, bank, e) for s, e in zip(skills, exams)]
    alt = [grade(s, q["bank"], e) for s, e in zip(q["skills"], exams)]
    return dict(
        pre=old,
        merged=alt,
        actual=alt if q["accept"] else old,
        validation=q["delta"],
        accepted=q["accept"],
        traces=np.stack(curves + [q["curve"]]),
        weights=np.stack([bank[0], bank[1], q["bank"][2]]),
        outputs=np.stack([s.c for s in skills + q["skills"]]),
    )


def stack(items):
    return {k: np.stack([v[k] for v in items]) for k in items[0]}


def run_a(seed):
    return stack([life(s) for s in range(seed + 1, seed + 49)])


def run_b(seed):
    return stack(
        [stack([pair(s, j) for j in (0, 1)]) for s in range(seed + 4000, seed + 4096)]
    )
