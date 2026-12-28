"""Show the first mixed replication episode with a checkpoint after step one."""

import json
from pathlib import Path
import numpy as np
from agent11 import Agent, ACTIONS, load_net
from world11 import setup, sampler, loss

SNAPSHOT = Path("session.json")


def episode():
    sample = sampler(610001)
    policy = load_net("paired/paired610001.npz")
    return setup(616001, "mixed", sample, policy)


def checkpoint():
    agent, answers, _ = episode()
    agent.step(answers.__getitem__)
    return json.dumps(agent.state(), indent=2, allow_nan=False) + "\n"


def replay():
    agent, answers, exam = episode()
    with np.load("paired/paired610001.npz") as f:
        log = f["log"][0, 5, 1]
    print("start", agent.model.core.n, len(agent.x), loss(agent.model, *exam))
    for t, row in enumerate(log):
        a, scores = agent.step(answers.__getitem__)
        mse = loss(agent.model, *exam)
        np.testing.assert_array_equal(scores, row[7:])
        np.testing.assert_array_equal(
            [*agent.history[-1], agent.model.core.n, mse],
            [row[0], row[1], row[2], row[3 + a]],
        )
        print(ACTIONS[a], agent.model.core.n, len(agent.x), mse)
        if t == 0:
            s = json.loads(SNAPSHOT.read_text())
            assert agent.state() == s
            agent = Agent.restore(s, agent.sampler, agent.policy)
    ref, answers, _ = episode()
    while not ref.done:
        ref.step(answers.__getitem__)
    assert agent.state() == ref.state()
    return agent


if __name__ == "__main__":
    replay()
