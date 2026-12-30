"""Neural prediction of the excess loss of relying on the agent's own older knowledge."""

import numpy as np
from scope09 import archive, local, observed_delta, mlp, rng

METHODS = ("select", "old", "recent", "ungrouped", "global", "rule", "open08")


class Evidence:
    def __init__(self, x, y, attr, current):
        self.x = x
        self.attr = attr
        self.k = archive(x, current)
        self.recent = local(x, y)
        old = np.take_along_axis(self.k[:, :-1], x[..., None], axis=-1)[..., 0]
        short = np.take_along_axis(self.recent[:, :-1], x[..., None], axis=-1)[..., 0]
        self.delta = observed_delta(old, short, y)
        self.match = old * y
        self.short = short * y

    def features(self, i, t, o):
        # Flattened row, time, requested object; context ends strictly before t.
        assert np.all(t >= 24)
        old = self.k[i, t, o]
        new = self.recent[i, t, o]
        pos = t[:, None] + np.arange(-24, 0)
        r = i[:, None]
        obj = self.x[r, pos]
        same = obj == o[:, None]
        similar = self.attr[r, obj] == self.attr[i, o, None, :]
        d = self.delta[r, pos]
        k = self.match[r, pos]
        recent = self.short[r, pos]
        shared = [abs(old), abs(new), old * new, abs(old - new)]
        grouped = []
        for w in (8, 24):
            sl = slice(-w, None)
            m = same[:, sl]
            shared.extend(
                [
                    m.sum(1),
                    d[:, sl].mean(1),
                    k[:, sl].mean(1),
                    recent[:, sl].mean(1),
                    (m * d[:, sl]).sum(1),
                    (m * k[:, sl]).sum(1),
                ]
            )
            for group in similar.transpose(2, 0, 1):
                g = group[:, sl]
                grouped.extend(
                    [g.mean(1), (g * k[:, sl]).mean(1), (g * d[:, sl]).mean(1)]
                )
        # Handwritten baseline: infer the more discriminating feature, use its local agreement.
        gap = (k[:, :, None] * (2 * similar - 1)).mean(1)
        j = abs(gap).argmax(1)
        chosen = similar[np.arange(len(i)), :, j]
        suppress = (k * chosen).sum(1) < 0
        return np.column_stack(shared + grouped), old, new, d.mean(1), suppress


def fit(seed, features, target):
    params = {}
    for prefix, use in (("ctx", True), ("flat", False)):
        f = features.copy()
        if not use:
            f[:, 16:] = 0
        mu = f.mean(0)
        sd = np.maximum(f.std(0), 0.08)
        net = mlp((f - mu) / sd, target[:, None], rng(seed, 92), False)
        params.update(
            {prefix + "_" + name: a for name, a in dict(mu=mu, sd=sd, **net).items()}
        )
    return params


def predict(state, f, prefix):
    def get(key):
        return state[prefix + "_" + key]

    a = (f - get("mu")) / get("sd")
    if prefix == "flat":
        a[:, 16:] = 0
    return (np.tanh(a @ get("a") + get("b")) @ get("c") + get("e"))[:, 0]


def forecast(state, row, live):
    f, k, recent, global_delta, rule = row
    delta = predict(state, f, "ctx")
    flat = predict(state, f, "flat")
    values = np.stack(
        [
            np.where(delta > 0, recent, k),
            k,
            recent,
            np.where(flat > 0, recent, k),
            np.where(global_delta > 0, recent, k),
            np.where(rule, recent, k),
            live,
        ]
    )
    return values, delta, np.stack([delta > 0, flat > 0, global_delta > 0, rule])
