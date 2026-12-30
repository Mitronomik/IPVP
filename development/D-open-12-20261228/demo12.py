"""Replay a correct rollback followed by a premature stop on an unfamiliar law."""

from pathlib import Path
import json
import numpy as np
from agent12 import Adaptive, load_review, GROUPS
from life12 import prior, setup, stream, loss

SNAP = Path("session.json")
SEED = 716001
MODE = "mixed_novel"


def start(group):
    sample, policy = prior(710001)
    a, answers, exam = setup(SEED, MODE, sample, policy)
    return Adaptive(a, load_review("raw/train710001.npz"), group), answers, exam


def advance(obj, answers):
    return obj.step(answers.__getitem__, lambda k: stream(SEED, MODE, k))


def checkpoint():
    obj, answers, _ = start("adaptive")
    advance(obj, answers)
    return json.dumps(obj.state(), indent=2, allow_nan=False) + "\n"


def replay():
    with np.load("raw/life710001.npz") as f:
        end = f["end"][0, 4]
    for i, group in enumerate(GROUPS):
        obj, answers, exam = start(group)
        while not obj.agent.done:
            advance(obj, answers)
        if group == "adaptive":
            resumed = Adaptive.restore(
                json.loads(SNAP.read_text()),
                obj.agent.sampler,
                obj.agent.policy,
                obj.nets,
            )
            while not resumed.agent.done:
                advance(resumed, answers)
            assert resumed.state() == obj.state()
        mse = loss(obj.agent.model, *exam)
        np.testing.assert_array_equal(
            end[i],
            [mse, obj.cost, obj.trials, len(obj.agent.x), obj.agent.model.core.n],
        )
        print(
            group,
            [
                (r["original"], r["action"], r.get("choice"), r["memory"], r["width"])
                for r in obj.log
            ],
            "MSE",
            mse,
            "J",
            obj.cost + mse,
        )


if __name__ == "__main__":
    replay()
