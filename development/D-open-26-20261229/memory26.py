"""Public observation API and saved v0.17 controller for inference."""

import json
from pathlib import Path
import numpy as np
from agent26 import Player, load
from memory25 import Memory as Base


class Memory(Base):
    @classmethod
    def saved(cls):
        path = Path(__file__).with_name("session.json")
        return cls.load(json.loads(path.read_text()))

    @classmethod
    def fresh(cls, seed, words):
        with np.load(
            Path(__file__).with_name("raw") / f"life{seed}.npz", allow_pickle=False
        ) as z:
            return cls(words, Player(seed, "long", load(z, "round1_0_")))
