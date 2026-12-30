"""Exploratory paired price responses and the cost of misallocated spending."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
K = np.array([0, 1, 1, 2], np.int8)


def record(data, panel, seed):
    def get(name):
        return data[panel+'_'+name]
    prices = data['tariffs']
    p, y = get('p').astype(float), get('y')
    a = get('choices')
    g = get('proposal')
    u = .24 - (p-y[:, None])**2
    count = K[a[:, :, 0]]
    rows = np.arange(len(y))
    out = dict(reduced=(count[:, 2] < count[:, 0]).mean(),
               increased=(count[:, 2] > count[:, 0]).mean(),
               any_increase=(np.diff(count, axis=1) > 0).any(1).mean(),
               switch_to_O=((count[:, 2] == 0) & (count[:, 0] > 0)).mean())
    for j, t in enumerate(prices):
        q = count[:, j]
        end = a[:, j, 0]
        util = u-t*K
        chosen = util[rows, end]
        gap = chosen[:, None] - util[rows[:, None], a[:, j, :]]
        info = dict(O=(q == 0).mean(), C=(end == 1).mean(), I=(end == 2).mean(),
                    both=(q == 2).mean(), paid=q.mean(),
                    gain_vs_old=gap[:, 6].mean(), gain_vs_rule=gap[:, 7].mean(),
                    old_paid=K[a[:, j, 6]].mean(), rule_paid=K[a[:, j, 7]].mean(),
                    gain_vs_random=chosen.mean()-get('random')[j].mean(),
                    gain_vs_blind=gap[:, 5].mean(), gain_vs_one=gap[:, 3].mean())
        for label, ids, diff in [('stop_1', q == 0, gap[:, 1]), ('stop_C', end == 1, gap[:, 2]),
                                 ('stop_I', end == 2, gap[:, 2]), ('buy_2', q == 2, gap[:, 3])]:
            info[label+'_n'] = int(ids.sum())
            info[label] = diff[ids].mean() if ids.any() else None
        # Decompose the equal-budget gap into excess and missing purchases on different rows.
        stream = np.random.default_rng([seed, (110 if panel == 'base' else 120)+j])
        over = []
        under = []
        for _ in range(64):
            r = stream.permutation(q)
            other = np.where(r == 2, 3, r*g[:, j])
            diff = chosen-util[rows, other]
            assert np.all(diff[q == r] == 0)
            over.append(diff[r > q].sum()/len(q))
            under.append(diff[r < q].sum()/len(q))
        info.update(excess_loss=np.mean(over), shortfall_loss=np.mean(under))
        assert abs(info['gain_vs_random']-sum((np.mean(over), np.mean(under)))) < 1e-12
        out.update({('low_', 'mid_', 'high_')[j]+k: v for k, v in info.items()})
    return out


if __name__ == '__main__':
    report = {}
    for panel in ('base', 'new'):
        values = []
        for seed in range(45001, 45014):
            with np.load(HERE / 'results' / f'line{seed}.npz', allow_pickle=False) as data:
                values.append(record(data, panel, seed))
        means = {}
        for k in values[0]:
            seq = [r[k] for r in values]
            means[k] = None if None in seq else float(np.mean(seq))
        report[panel] = dict(line_means=means, lines=values)
    print(json.dumps(report, indent=2, allow_nan=False))
