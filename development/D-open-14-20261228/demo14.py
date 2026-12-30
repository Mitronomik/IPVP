"""Reproduce the first 14A life that accepted a merge, with resume at task 7."""

from pathlib import Path
import json
import numpy as np
from agent14 import Agent
from lab14 import schedule, draw, grade, command

SNAP = Path("session.json")
SEED = 910003


def play(pause=False):
    a = Agent(SEED)
    with np.load("raw/life910001.npz") as f:
        rows = f["rows"][1, 0]
        heads = f["final_head"][1]
    exams = []
    for i, k in enumerate(schedule(SEED)):
        data, exam = draw(SEED, i, k, novel=i == 13)
        exams.append(exam)
        if i == 7 and pause:
            b = Agent.load(json.loads(SNAP.read_text()))
            assert b.state() == a.state()
        result = a.observe(*data, command(SEED, i))
        if i >= 7 and pause:
            b.observe(*data, command(SEED, i))
            assert b.state() == a.state()
        e = grade(a.skills[i], a.bank, exam)
        np.testing.assert_equal(e, rows[i, 8])
        if pause:
            print(
                i + 1,
                result["skill"].ids,
                "created",
                a.history[-1]["created"],
                "merged",
                bool(rows[i, 3]),
                "bank",
                list(a.bank),
                "MSE",
                round(e, 6),
            )
        if i == 6 and not pause:
            return json.dumps(a.state(), indent=2, allow_nan=False) + "\n"
    for i, s in enumerate(a.skills):
        np.testing.assert_equal(grade(s, a.bank, exams[i]), rows[i, 9])
        np.testing.assert_array_equal(s.c.ravel(), heads[i, : s.c.size])
    return a


if __name__ == "__main__":
    play(True)
