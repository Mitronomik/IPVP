"""Small public API to run one episode using v0.10 programs and the v0.11 index."""

from pathlib import Path
import numpy as np
from agent20 import Ranker, Window
from complement20 import context, pick, paired_feedback
from world20 import SEEDS, book
from run20 import restore

ROOT = Path(__file__).resolve().parent


class Memory:
    def __init__(self, words, ranker, method="joint"):
        if method not in ("joint", "individual", "residual", "frozen"):
            raise ValueError(method)
        if len(set(words)) != len(words) or any(
            len(w) < 2 or set(w) - set("SCQM") for w in words
        ):
            raise ValueError("invalid programs")
        self.words = list(words)
        self.ranker = ranker
        self.method = method
        self.pending = None

    @classmethod
    def saved(cls, series=SEEDS[0], index=0, method="joint"):
        path = "complement/extra" if method == "joint" else "raw/main"
        with np.load(ROOT / f"{path}{series}.npz") as f:
            a = restore(f, index)[0]
        return cls(book(series, index), a, method)

    def select(self, x, y, validation=16):
        if self.pending is not None:
            raise RuntimeError("finish or discard previous feedback first")
        win = Window(
            self.words, np.array(x, copy=True), np.array(y, copy=True), validation
        )
        features = win.features
        if not self.words:
            ids = []
        elif self.method in ("joint", "residual"):
            lead, features = context(win)
            ids = pick(
                lead,
                features[:, 3]
                if self.method == "residual"
                else self.ranker.scores(features),
            )
        elif self.method == "individual":
            ids = self.ranker.retrieve(win)
        else:
            ids = np.argsort(-features[:, 1], kind="stable")[:3].tolist()
        graph, _, each, _ = win.search(ids)
        self.pending = win, features, ids, each
        return graph, [self.words[i] for i in ids]

    def finish(self, x=None, y=None):
        """Pass fresh observations for learning, or neither to leave weights frozen."""
        if self.pending is None:
            raise RuntimeError("select first")
        win, f, ids, each = self.pending
        if (x is None) != (y is None):
            raise ValueError("feedback needs both x and y")
        if x is not None and ids:
            if self.method == "joint" and len(ids) > 1:
                self.ranker.update(f[ids[1:]], paired_feedback(win, ids, x, y))
            elif self.method == "individual":
                self.ranker.update(f[ids], win.feedback(each, x, y))
        self.pending = None

    def state(self):
        if self.pending is not None:
            raise RuntimeError("call finish() before saving")
        return {
            "words": self.words,
            "method": self.method,
            "ranker": self.ranker.state(),
        }

    @classmethod
    def load(cls, state):
        return cls(state["words"], Ranker.load(state["ranker"]), state["method"])
