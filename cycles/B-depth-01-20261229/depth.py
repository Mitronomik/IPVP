"""B-depth-01. Short internal plans on immutable sensor observations."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path

import torch
from torch import nn
import numpy as np

SEEDS = tuple(range(41001, 41014))
MODES = ("base", "new", "shift", "noise")
K = np.array([1, 2, 4], dtype=np.int16)
PRICE = 0.010
T = 2.178813
PRED_STEPS = 600
GATE_STEPS = 800


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def rng(seed, stage):
    return np.random.default_rng(np.random.SeedSequence([seed, stage]))


def draw(r, mode, size):
    """Output complete observations, then a separate binary label."""
    if mode == "shift":
        n = np.ones((size, 4), dtype=np.int8)
        n[:size // 2, 0] = 7
        n[size // 2:, 3] = 7
    else:
        vals = [0, 2, 4, 6] if mode == "new" else [0, 1, 3, 7]
        n = r.choice(vals, (size, 4), p=[.30, .30, .25, .15]).astype(np.int8)
    y = r.integers(2, size=size, dtype=np.int8)
    signs = 2 * r.integers(2, size=(size, 3), dtype=np.int8) - 1
    truth = (2 * y[:, None] - 1) * paths(signs)
    correct = r.binomial(n, 0.5 if mode == "noise" else 0.8)
    count = (truth * (2 * correct - n)).astype(np.int8)
    return np.column_stack((n, count, signs)), y


def paths(signs):
    return np.column_stack((np.ones(len(signs), dtype=np.int8),
                            np.cumprod(signs, axis=1, dtype=np.int8)))


def known(x):
    # For p(correct)=.8, evidence with known polarity has log odds log(4).
    total = np.sum(x[:, 4:8] * paths(x[:, 8:]), axis=1)
    return 1 / (1 + np.exp(-math.log(4) * total))


class Core(nn.Module):
    """One sign-equivariant recurrent block, applied at all four sites."""
    def __init__(self):
        super().__init__()
        self.cell = nn.Linear(9, 8, bias=False)
        self.head = nn.Linear(8, 1, bias=False)

    def start(self, x):
        return x.new_zeros((len(x), 4, 8))

    def advance(self, x, state):
        right = state[:, 1:] * x[:, 8:, None]
        message = torch.cat((right, torch.zeros_like(state[:, :1])), dim=1)
        return torch.tanh(self.cell(torch.cat((x[:, 4:8, None] / 3, message), dim=2)))

    def read(self, h):
        return torch.sigmoid(self.head(h[:, 0]).squeeze(1))

    def forward(self, x):
        h = self.start(x)
        answers = []
        for j in range(1, 5):
            h = self.advance(x, h)
            if j != 3:
                answers.append(self.read(h))
        return torch.stack(answers, dim=1)


class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 2))

    def forward(self, x, first):
        f = torch.cat((x[:, :8].abs() / 7, (first[:, None] - .5).abs() * 2), 1)
        return self.model(f)


def choose(gain, price):
    value = np.column_stack((np.zeros(len(gain)), gain)) - price * K
    return value.argmax(1).astype(np.int8)


@torch.no_grad()
def act(core, gate, x):
    """No label, hidden mode, later answer or additional observations enter the gate."""
    state = core.advance(x, core.start(x))
    first = core.read(state)
    gain = gate(x, first).numpy()
    selected = choose(gain, PRICE)
    prob = first.clone()
    spent = np.ones(len(x), np.int8)
    for step in (2, 3, 4):
        active = np.flatnonzero(K[selected] >= step)
        if len(active):
            state[active] = core.advance(x[active], state[active])
            spent[active] += 1
            if step in (2, 4):
                prob[active] = core.read(state[active])
    np.testing.assert_array_equal(spent, K[selected])
    return selected, gain, prob.numpy()


def fit(seed, p_steps=PRED_STEPS, g_steps=GATE_STEPS):
    torch.manual_seed(seed)
    core = Core()
    learn = torch.optim.Adam(core.parameters(), lr=.015)
    r = rng(seed, 1)
    p_loss = np.empty(p_steps, np.float32)
    for i in range(p_steps):
        x, y = draw(r, "base", 128)
        prob = core(torch.Tensor(x))
        loss = (prob - torch.Tensor(y)[:, None]).square().mean()
        learn.zero_grad()
        loss.backward()
        learn.step()
        p_loss[i] = loss.item()
    core.eval().requires_grad_(False)
    gate = Gate()
    learn = torch.optim.Adam(gate.parameters(), lr=.008)
    r = rng(seed, 2)
    g_loss = np.empty(g_steps, np.float32)
    arms = np.empty((g_steps, 3), np.int16)
    for i in range(g_steps):
        x, y = draw(r, "base", 128)
        z = torch.Tensor(x)
        a = r.integers(3, size=len(x))
        arms[i] = np.bincount(a, minlength=3)
        p = core(z)
        target = torch.Tensor(y)
        delta = (p[:, 0] - target).square() - (p[torch.arange(len(x)), a] - target).square()
        value = gate(z, p[:, 0])
        # Only the sampled additional depth gives a target. At depth 1 gain is zero by definition.
        gain = torch.cat((torch.zeros(len(x), 1), value), dim=1)
        loss = (gain[torch.arange(len(x)), a] - delta).square().mean()
        learn.zero_grad()
        loss.backward()
        learn.step()
        g_loss[i] = loss.item()
    gate.eval().requires_grad_(False)
    return core, gate, dict(p_loss=p_loss, g_loss=g_loss, g_counts=arms)


def utility(p, y):
    return .25 - (p.astype(np.float64) - y[:, None]) ** 2 - PRICE * K


def simple(p, lo, hi):
    u = np.abs(p[:, 0].astype(np.float64) - .5)
    return np.where(u < lo, 2, np.where(u < hi, 1, 0)).astype(np.int8)


def pick(v, ids):
    return v[np.arange(len(ids)), ids]


def controls(p, y):
    reward = utility(p, y)
    fixed = int(reward.mean(0).argmax())
    grid = np.arange(21) / 40
    options = [(lo, hi) for lo in grid for hi in grid if hi >= lo]
    lo, hi = max(options, key=lambda a: pick(reward, simple(p, *a)).mean())
    return fixed, float(lo), float(hi)


def matched(selected, p, r):
    # These are matched on counts, without outcomes and without extra predictions for assignment.
    lottery = np.stack([r.permutation(selected) for _ in range(128)])
    order = np.argsort(abs(p[:, 0] - .5), kind='stable')
    rank = np.empty_like(selected)
    rank[order] = np.sort(selected)[::-1]
    return lottery, rank


def panel(seed, index, core, gate, cal, size):
    mode = MODES[index]
    x, y = draw(rng(seed, 11 + index), mode, size)
    z = torch.Tensor(x)
    a, gain, used = act(core, gate, z)
    pred = core(z).numpy()
    np.testing.assert_allclose(used, pick(pred, a), rtol=0, atol=2e-6)
    lottery, rank = matched(a, pred, rng(seed, 21 + index))
    fixed, lo, hi = cal
    t = simple(pred, lo, hi)
    u = utility(pred, y)
    random_mean = u[np.arange(size), lottery].mean()
    score = pick(u, a)
    rem = size // 2
    exact = .25 - (known(x) - y)**2 - PRICE
    stats = dict(seed=seed, mode=mode, n=size, fixed_passes=K[fixed],
                 lo=lo, hi=hi, net=score.mean(),
                 brier=((pick(pred,a).astype(np.float64)-y)**2).mean(),
                 avg_depth=K[a].mean(), depth_before=K[a[:rem]].mean(),
                 depth_after=K[a[rem:]].mean(),
                 cheap=K[choose(gain,.002)].mean(), expensive=K[choose(gain,.05)].mean(),
                 fixed=u[:,fixed].mean(), lottery=random_mean,
                 confidence=pick(u,t).mean(), matched=pick(u,rank).mean(), known=exact.mean())
    for i,k in enumerate(K):
        stats[f"share{k}"] = np.mean(a == i)
        stats[f"always{k}"] = u[:,i].mean()
    stats['pass'] = int(
        sum(stats[f'share{k}'] >= .10 for k in K) >= 2
        and stats['cheap'] - stats['expensive'] >= .25
        and all(stats['net'] - stats[v] >= .003 for v in ('fixed', 'lottery'))
        and all(stats['net'] > stats[v] for v in ('confidence', 'matched')))
    raw = dict(x=x, y=y, p=pred, gain=gain, pick=a, actual=used,
               rank=rank, simple=t)
    return stats, raw


def simulate(seed, smoke=False):
    core, gate, arrays = fit(seed, 5, 6) if smoke else fit(seed)
    for key, module in [('core',core),('gate',gate)]:
        for name, a in module.state_dict().items():
            arrays[f'{key}.{name}'] = a.numpy()
    x, y = draw(rng(seed,3), 'base', 128 if smoke else 2048)
    cal=controls(core(torch.Tensor(x)).numpy(), y)
    arrays['calibration'] = np.array(cal)
    rows=[]
    for i in range(4):
        record, raw = panel(seed, i, core, gate, cal, 32 if smoke else 1024)
        rows.append(record)
        arrays.update({f'{MODES[i]}_{k}':v for k,v in raw.items()})
    return rows,arrays


def interval(x):
    m = float(x.mean())
    h = T * x.std(ddof=1) / math.sqrt(len(x))
    return [m,float(m-h),float(m+h)]


def summarize(rows):
    results = {}
    for mode in MODES:
        sub = [v for v in rows if v['mode']==mode]
        assert [int(r['seed']) for r in sub] == list(SEEDS)
        cols = {k:np.array([float(v[k]) for v in sub]) for k in sub[0]
                if k not in ('seed','mode','pass','n')}
        d = {k:interval(v) for k,v in cols.items() if k not in ('lo','hi','fixed_passes')}
        for baseline in ('fixed','lottery','confidence','matched','always1','always2','always4','known'):
            d[f'vs_{baseline}'] = interval(cols['net']-cols[baseline])
        d['depth_shift'] = interval(cols['depth_after'] - cols['depth_before'])
        d['depth_price'] = interval(cols['cheap']-cols['expensive'])
        d['passing_lines'] = sum(int(r['pass']) for r in sub)
        results[mode]=d
    def better(mode):
        return all(results[mode][f'vs_{key}'][1]>0 for key in ('fixed','lottery','confidence','matched'))
    success = results['base']['passing_lines']>=10 and better('base')
    results['decision'] = dict(primary=success, transfer=success and better('new'),
                               reacts_to_shift=results['shift']['depth_shift'][1]>0)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    p=parser.parse_args().destination
    if not __debug__:
        raise RuntimeError('Run without -O')
    setup()
    p.mkdir(parents=True, exist_ok=False)
    rows=[]
    for seed in SEEDS:
        stats, data = simulate(seed)
        rows.extend(stats)
        np.savez_compressed(p/f'line{seed}.npz',**data)
        print(seed,'complete',flush=True)
    with (p/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    summary=summarize(rows)
    (p/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    (p/'versions.json').write_text(json.dumps(dict(torch=torch.__version__,numpy=np.__version__,
        python=platform.python_version(),machine=platform.machine(),os=platform.system()),indent=2)+'\n')
    print(summary['decision'])


if __name__=='__main__':
    main()
