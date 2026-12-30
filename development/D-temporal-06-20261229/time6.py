"""D-temporal-06. Address from past purchases, then accept or decline advice."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT / 'D-temporal-04-20261229'
if not PREV.exists():
    PREV = ROOT / 'time4'
sys.path.insert(0, str(PREV))
import time4 as prior

T = 192
SEEDS = tuple(range(860601, 860614))
WIDTHS = (4, 12, 32)
SCALE = np.sqrt(np.array(WIDTHS, dtype='float32'))[None, None, :, None]
POLICIES = ('net', 'coin', 'empty', 'I', 'C', 'rule')
LIMITS = dict(vs_auto=.015, vs_coin=.005, before=.60, late=.60, recovery=.15, refusal_gap=.25)
NULL = dict(vs_auto=0., vs_coin=0., before=.50, late=.50, recovery=0., refusal_gap=0.)


def digest(d):
    h = hashlib.sha256()
    for k in sorted(d):
        a = np.ascontiguousarray(d[k])
        h.update(repr((k, a.shape, a.dtype.str)).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()


def generate(seed, gate, stage, n):
    assert n % 32 == 0
    d = prior.draw(seed, stage, n*T, False)
    x, L, R = prior.features(d['history'])
    confidence = prior.score(gate, x, x[:, -1])[:, 0]
    shape = n, T
    blocked = n//16, 16, T
    u = prior.rng(seed, stage+1)
    buy = (u.random(blocked).argsort(1).argsort(1) < 8)
    truth = d['phase']
    wrong = (L != truth).reshape(blocked)
    raw = dict(history=d['history'].reshape(n, T, 12), buy=buy.reshape(shape),
               L=L.reshape(shape), R=R.reshape(shape), phase=truth.reshape(shape),
               confidence=confidence.reshape(shape))
    # Rank 2 of 8 as misses in each stratum. For C, prefer an error already made.
    for arm in ('I', 'C'):
        order = u.random(blocked) + 3*buy
        if arm == 'C':
            order -= wrong
        hit = (order.argsort(1).argsort(1) % 8 >= 2).ravel()
        error = (truth + u.integers(1, 4, len(L), dtype='int8')) % 4
        if arm == 'C':
            error = np.where(L != truth, L, error)
        raw[arm] = np.where(hit, truth, error).reshape(shape)
        for paid in (buy, ~buy):
            assert np.all((paid & hit.reshape(blocked)).sum(1) == 6)
    v = prior.rng(seed, stage+2)
    g = n//16
    test = stage == 300
    start = v.permutation(np.arange(g) % 2) if test else v.integers(2, size=g)
    raw.update(start=np.repeat(start, 16).astype('int8'),
               S=np.repeat(v.integers(80, 113, size=g), 16).astype('int16'),
               switch=np.repeat(np.ones(g, bool) if test else v.random(g) < .5, 16),
               coin=v.integers(2, size=shape, dtype=np.int8))
    return raw


def address(d, change):
    return d['start'][:, None] ^ ((np.arange(T) >= d['S'][:, None]) &
                                  d['switch'][:, None] & change)


class Memory:
    def __init__(self, n):
        self.past = np.full((n, 32), 8, np.int8)
        self.counts = np.zeros((n, 9, 3), np.int16)

    def read(self, i):
        counts = self.counts[i, :8].reshape(-1, 2, 4, 3)
        return (counts.transpose(0, 1, 3, 2) / SCALE).reshape(-1, 2, 12)

    def rule(self, i, tie):
        counts = self.counts[i, :8, 1].reshape(-1, 2, 4).astype(int)
        num = 1 + counts[:, :, ::2].sum(2)
        den = 2 + counts.sum(2)
        a, b = num[:, 0]*den[:, 1], num[:, 1]*den[:, 0]
        return np.where(a == b, tie, b > a).astype('int8')

    def push(self, i, a, same, correct):
        token = 4*a + same.astype('int8') + 2*correct.astype('int8')
        for j, width in enumerate(WIDTHS):
            self.counts[i, self.past[i, -width], j] -= 1
            self.counts[i, token, j] += 1
        self.past[i, :-1] = self.past[i, 1:]
        self.past[i, -1] = token


def order_inputs(x, a):
    j = np.arange(len(a))
    return np.column_stack((x[j, a], x[j, 1-a]))


def reading(d, i, t, a, role):
    return np.where(a == role[i, t], d['I'][i, t], d['C'][i, t])


def sample(d):
    role = address(d, True)
    mem = Memory(len(role))
    data = []
    for t in range(T):
        i = np.flatnonzero(d['buy'][:, t])
        a = d['coin'][i, t]
        past = order_inputs(mem.read(i), a)
        obs = reading(d, i, t, a, role)
        same = obs == d['L'][i, t]
        correct = obs == d['phase'][i, t]
        inp = np.column_stack((past, d['confidence'][i, t], same))
        y = np.column_stack((d['L'][i, t] == d['phase'][i, t], correct))
        data.append((inp, y))
        mem.push(i, a, same, correct)
    return tuple(np.vstack(q) for q in zip(*data))


@torch.no_grad()
def accept(net, data):
    scores = net(torch.from_numpy(data)).numpy()
    return (scores[:, 1] > scores[:, 0]) | (data[:, -1] == 1)


@torch.no_grad()
def select(net, x, tie):
    y = np.vstack([x.reshape(-1, 24), x[:, ::-1].reshape(-1, 24)])
    a, b = net(torch.from_numpy(y)).numpy().reshape(2, -1)
    return np.where(a == b, tie, b > a).astype('int8')


def train(seed, gate, smoke):
    nets, state, hashes = {}, {}, {}
    for j, tag in enumerate(('adopt', 'select'), 1):
        d = generate(seed, gate, 100*j, 32 if smoke else 384)
        x, y = sample(d)
        hashes[tag+'_stream'] = digest(d)
        if tag == 'select':
            use = accept(nets['adopt'], x)
            y = np.where(use, y[:, 1], y[:, 0])[:, None]
            x = x[:, :24].copy()
        inp, target = torch.from_numpy(x), torch.Tensor(y)
        torch.manual_seed(seed*10+j)
        model = nn.Sequential(nn.Linear(x.shape[1], 24), nn.Tanh(), nn.Linear(24, 12),
                              nn.Tanh(), nn.Linear(12, y.shape[1]))
        opt = torch.optim.Adam(model.parameters(), lr=.003)
        batches = prior.rng(seed, 400+j).integers(len(x), size=(20 if smoke else 1000, 512))
        hashes[tag+'_training'] = digest(dict(x=x, y=y, batches=batches))
        losses = np.empty(len(batches), np.float32)
        for k, ids in enumerate(batches):
            loss = nn.functional.binary_cross_entropy_with_logits(model(inp[ids]), target[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses[k] = loss.detach().item()
        state[tag+'_loss'] = losses
        nets[tag] = model.eval()
        state.update({tag+'_'+key: w.numpy() for key, w in model.state_dict().items()})
    return nets, state, hashes


def roll(d, nets, change, policy):
    role = address(d, change)
    memory = Memory(len(role))
    out = np.full(role.shape, -1, np.int8)
    for t in range(T):
        i = np.flatnonzero(d['buy'][:, t])
        tie = d['coin'][i, t]
        x = memory.read(i)
        if policy == 'empty':
            x.fill(0.)
        if policy in ('net', 'empty'):
            a = select(nets['select'], x, tie)
        elif policy == 'coin':
            a = tie
        elif policy == 'rule':
            a = memory.rule(i, tie)
        elif policy in ('I', 'C'):
            a = role[i, t] ^ int(policy == 'C')
        else:
            raise ValueError(policy)
        obs = reading(d, i, t, a, role)
        same = obs == d['L'][i, t]
        conf = d['confidence'][i, t]
        use = ((conf < .75) | same if policy == 'rule' else
               accept(nets['adopt'], np.column_stack((order_inputs(x, a), conf, same))))
        out[i, t] = a + 2*use
        memory.push(i, a, same, obs == d['phase'][i, t])
    return out


def evaluate(d, nets):
    actions = np.array([[roll(d, nets, mode, k) for k in POLICIES] for mode in (False, True)])
    pre = np.arange(T) < d['S'][:, None]
    np.testing.assert_array_equal(actions[0][:, pre], actions[1][:, pre])
    assert np.all((actions >= 0) == d['buy'][None, None]) and np.all(actions < 4)
    d['action'] = actions


def summarize(seed, d):
    truth, L, paid = d['phase'], d['L'], d['buy']
    off = np.arange(T) - d['S'][:, None]
    windows = dict(before=(off >= -48) & (off < 0), early=(off >= 0) & (off < 16),
                   late=np.broadcast_to(np.arange(T) >= 144, paid.shape))
    rows, values = [], {}
    for j, name in enumerate(('stable', 'change')):
        role = address(d, bool(j))
        for p, k in enumerate(POLICIES + ('auto', 'threshold')):
            a = d['action'][j, p if p < len(POLICIES) else 0]
            is_i = a % 2 == role
            advice = np.where(is_i, d['I'], d['C'])
            use = a >= 2
            if k == 'auto':
                use = paid
            if k == 'threshold':
                use = paid & ((d['confidence'] < .75) | (advice == L))
            correct = np.where(use, advice, L) == truth
            clash = paid & (advice != L)
            defend = clash & (L == truth)
            repair = clash & (advice == truth)
            if not (defend.any() and repair.any() and all((w & paid).any() for w in windows.values())):
                raise ValueError('Insufficient group for scoring')
            row = dict(seed=seed, mode=name, policy=k, paid=int(paid.sum()),
                       paid_sensor=float((advice == truth)[paid].mean()),
                       paid_final=float(correct[paid].mean()), accuracy=float(correct.mean()),
                       reward=float(correct.mean()-.15*paid.mean()),
                       rate_I=float(is_i[paid].mean()),
                       **{label: float(is_i[w & paid].mean()) for label,w in windows.items()},
                       defend_n=int(defend.sum()), repair_n=int(repair.sum()),
                       reject_on_L=float((~use)[defend].mean()),
                       reject_on_sensor=float((~use)[repair].mean()),
                       repaired=float(correct[paid & (L != truth)].mean()),
                       damaged=float((~correct)[paid & (L == truth)].mean()))
            rows.append(row)
            values[name, k] = row
    a = values['change', 'net']
    line = dict(seed=seed, before=a['before'], early=a['early'], late=a['late'],
                recovery=a['late']-a['early'],
                refusal_gap=a['reject_on_L']-a['reject_on_sensor'],
                **{'vs_'+k: a['reward']-values['change', k]['reward']
                   for k in POLICIES[1:]+('auto', 'threshold')},
                net=a['reward'], stable_late=values['stable','net']['late'],
                stable_early=values['stable','net']['early'],
                always_L=float((L == truth).mean()),
                raw_I=float((d['I'] == truth)[paid].mean()),
                raw_C=float((d['C'] == truth)[paid].mean()))
    line['passed'] = bool(min(a['defend_n'], a['repair_n']) >= 100 and
                          all(line[k] >= v for k,v in LIMITS.items()))
    return rows, line


def estimate(arr):
    mean = float(np.mean(arr))
    error = 2.178813 * float(np.std(arr, ddof=1)) / np.sqrt(len(arr))
    return dict(mean=mean, low=mean-error, high=mean+error)


def combine(lines):
    assert len(lines) == 13
    stats = {k: estimate([row[k] for row in lines]) for k in lines[0] if k not in ('seed','passed')}
    bounds = all(stats[k]['low'] > v for k,v in NULL.items())
    passed = sum(int(r['passed']) for r in lines)
    return dict(passing=passed, lower_bounds=bool(bounds), primary=bool(passed >= 10 and bounds),
                estimates=stats)


def run(folder, check=False, smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    def archive(name, data):
        file = folder / (name+'.npz')
        if check:
            with np.load(file, allow_pickle=False) as actual:
                assert set(data) == set(actual.files)
                for k, v in data.items():
                    np.testing.assert_array_equal(v, actual[k], strict=True)
        else:
            with file.open('xb') as f:
                np.savez_compressed(f, **data)

    keys = [869908] if smoke else list(SEEDS)
    rows, lines, provenance = [], [], []
    for seed, previous in zip(keys, prior.SEEDS):
        gate_file = PREV / 'results' / f'weights_{previous}.npz'
        with np.load(gate_file, allow_pickle=False) as z:
            gate = prior.restore(z, 'agent')
        nets, state, hashes = train(seed, gate, smoke)
        d = generate(seed, gate, 300, 32 if smoke else 64)
        evaluate(d, nets)
        archive(f'weights_{seed}', state)
        archive(f'events_{seed}', d)
        provenance.append(dict(seed=seed, gate_seed=previous,
                               gate_file_sha256=hashlib.sha256(gate_file.read_bytes()).hexdigest(),
                               **hashes, evaluation=digest(d), model=digest(state)))
        report, line = summarize(seed, d)
        rows.extend(report)
        lines.append(line)
        print(seed, 'verified' if check else 'complete', flush=True)
    prior.table(folder / 'metrics.csv', rows, check)
    prior.table(folder / 'lines.csv', lines, check)
    prior.table(folder / 'inputs.csv', provenance, check)
    versions = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    threads=torch.get_num_threads(), machine=platform.machine(), seeds=keys,
                    prior_code_sha256=hashlib.sha256((PREV/'time4.py').read_bytes()).hexdigest())
    result = combine(lines) if not smoke else dict(smoke=True)
    for name,value in [('versions', versions), ('summary', result)]:
        path = folder / (name+'.json')
        text = json.dumps(value, indent=2, allow_nan=False)+'\n'
        if check:
            assert path.read_text() == text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in result.items() if k != 'estimates'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    run(args.out, args.check, args.smoke)
