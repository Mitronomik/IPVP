"""Resume the first prespecified nonlinear life from its mid-life checkpoint."""

from pathlib import Path
import json
import numpy as np
from integrated10 import Agent
from life10 import as_json, act, block, resume, KEYS

FIT = 510001
KIND = "curved_gap"
LIFE = FIT + 8000
CHECKPOINT = Path("life/session.json")


def network():
    with np.load(f"raw/{FIT}.npz") as f:
        return {k: f[k] for k in ("mu", "sd", "a", "b", "c", "e")}


def checkpoint():
    with np.load(f"life/{FIT}.npz") as z:
        a = resume(LIFE, KIND, network(), z["queries"][0, 1], 8)
    return (
        as_json(
            dict(
                version="0.1",
                controller=FIT,
                life=LIFE,
                kind=KIND,
                state=a.state(),
                network=a.network,
            )
        )
        + "\n"
    )


def restore():
    obj = json.loads(CHECKPOINT.read_text())
    net = {k: np.asarray(v) for k, v in obj["network"].items()}
    return Agent.load(obj["state"], net)


def demonstration():
    agent = restore()
    with np.load(f"life/{FIT}.npz") as z:
        for t in range(agent.round, 16):
            row = act(agent, block(LIFE, KIND, t))
            np.testing.assert_array_equal(row, z["rows"][0, 1, t, 0])
            assert agent.queries == [int(k) for k in z["queries"][0, 1, t] if k >= 0]
            print(
                json.dumps(
                    dict(block=t + 1, commands=agent.queries, **dict(zip(KEYS, row)))
                )
            )
        assert as_json(agent.model.serial()) == as_json(
            json.loads(z["models"][0, 1])[0]
        )


if __name__ == "__main__":
    demonstration()
