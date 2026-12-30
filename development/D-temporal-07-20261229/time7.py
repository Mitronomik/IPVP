"""D-temporal-07. Address choice without literal copies of an erroneous memory answer."""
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
SIX = ROOT/'D-temporal-06-20261229'
if not SIX.exists():
    SIX = ROOT/'time6'
sys.path.insert(0, str(SIX))
import time6 as old
prior = old.prior

SEEDS = tuple(range(870701, 870714))
WORLDS = ('clean', 'copy', 'null')
MODES = ('stable', 'change')
NETS = ('frozen', 'trained', 'paired')
POLICIES = NETS + ('coin', 'I', 'C', 'rule', 'repair')
LIMITS = dict(gain=.005, before=.60, late=.60, recovery=.15)
NULL = dict(gain=0., before=.50, late=.50, recovery=0.)
T = old.T


def worlds(d, seed, stage):
    """Keep the original masks, remove all literal copies of wrong L, add a null."""
    truth, L, buy = d['phase'], d['L'], d['buy']
    rng = prior.rng(seed, stage+3)
    blocked = len(buy)//16, 16, T

    def clean(tip):
        # Exclude offsets 0 (truth) and the incorrect L. If L is correct we
        # keep the original reading. Thus the two remaining distractors are uniform.
        relative = (L-truth) % 4
        choice = rng.integers(1, 3, size=truth.shape, dtype=np.int8)
        replacement = (truth+choice+(choice >= relative)) % 4
        return np.where((L != truth) & (tip != truth), replacement, tip)

    I, C = clean(d['I']), clean(d['C'])
    order = rng.random(blocked)+3*buy.reshape(blocked)
    miss = (order.argsort(1).argsort(1) % 8 < 2).reshape(truth.shape)
    wrong = (truth+rng.integers(1, 4, size=truth.shape, dtype=np.int8)) % 4
    J = clean(np.where(miss, wrong, truth))
    out = dict(d, I=np.stack([I, d['I'], I]), C=np.stack([C, d['C'], J]))
    for k in ('I', 'C'):
        z = out[k]
        assert np.array_equal(z[0] == truth, z[1] == truth)
        assert not np.any((z[[0,2]] == L) & (L != truth))
        for mask in (buy, ~buy):
            assert np.all(((z == truth) & mask).reshape(3, *blocked).sum(2) == 6)
    return out


def network():
    return nn.Sequential(nn.Linear(24, 24), nn.Tanh(), nn.Linear(24, 12),
                         nn.Tanh(), nn.Linear(12, 1))


def restore(z, prefix):
    net = network()
    net.load_state_dict({k:torch.from_numpy(z[prefix+'_'+k]) for k in net.state_dict()})
    return net.eval()


def sample(d, world):
    # old.sample only reads the advice from the randomly assigned address.
    xy = dict(d, I=d['I'][world], C=d['C'][world])
    x, y = old.sample(xy)
    return x[:, :24].copy(), np.where(x[:, 24] < .75, y[:, 1], y[:, 0])[:, None]


def train_pair(seed, gate, smoke):
    d = worlds(old.generate(seed, gate, 200, 32 if smoke else 384), seed, 200)
    hashes = dict(training_stream=old.digest(d))
    state, models = {}, {}
    batches = prior.rng(seed, 402).integers(d['buy'].sum(), size=(20 if smoke else 1000, 512))
    for j, tag in enumerate(NETS[1:]):
        x, y = sample(d, j)
        if j == 0:
            previous = y
        assert np.array_equal(previous, y)
        hashes[tag+'_training'] = old.digest(dict(x=x, y=y, batches=batches))
        torch.manual_seed(seed*10+2)
        net = network()
        opt = torch.optim.Adam(net.parameters(), lr=.003)
        rows, targets = torch.from_numpy(x), torch.Tensor(y)
        losses = np.empty(len(batches), np.float32)
        for k, ids in enumerate(batches):
            loss = nn.functional.binary_cross_entropy_with_logits(net(rows[ids]), targets[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses[k] = loss.detach().item()
        state[tag+'_loss'] = losses
        state.update({tag+'_'+key:w.numpy() for key,w in net.state_dict().items()})
        models[tag] = net.eval()
    return models, state, hashes


def repairs(memory, i, tie):
    counts = memory.counts[i, :8, 1].reshape(-1, 2, 4).astype(int)
    num = 1+counts[:, :, 2]
    den = 2+counts.sum(2)
    a, b = num[:, 0]*den[:, 1], num[:, 1]*den[:, 0]
    return np.where(a == b, tie, b > a).astype('int8')


def roll(d, policy, net=None):
    """Vectorize worlds and continuations. History is private to each trajectory."""
    n = len(d['buy'])
    w, m = len(WORLDS), len(MODES)
    role = np.stack([old.address(d, change) for change in (False, True)])
    out = np.full((w, m, n, T), -1, np.int8)
    memory = old.Memory(w*m*n)
    for t in range(T):
        paid = np.flatnonzero(d['buy'][:, t])
        i = (paid[None,:]+n*np.arange(w*m)[:,None]).ravel()
        tie = np.tile(d['coin'][paid,t], w*m)
        if policy in NETS:
            a = old.select(net, memory.read(i), tie)
        elif policy == 'rule':
            a = memory.rule(i, tie)
        elif policy == 'repair':
            a = repairs(memory, i, tie)
        elif policy == 'coin':
            a = tie
        elif policy in ('I','C'):
            a = np.tile((role[:,paid,t] ^ int(policy == 'C')).ravel(), w)
        else:
            raise ValueError(policy)
        a3 = a.reshape(w, m, -1)
        out[:,:,paid,t] = a3
        if policy in NETS+('rule','repair'):
            obs = np.where(a3 == role[:,paid,t], d['I'][:,None,paid,t], d['C'][:,None,paid,t])
            same = obs == d['L'][paid,t]
            correct = obs == d['phase'][paid,t]
            memory.push(i, a, same.ravel(), correct.ravel())
    return out


def evaluate(d, nets):
    actions = np.stack([roll(d, p, nets.get(p)) for p in POLICIES], axis=2)
    pre = np.arange(T) < d['S'][:,None]
    assert np.array_equal(actions[:,0][:,:,pre], actions[:,1][:,:,pre])
    assert np.all((actions >= 0) == d['buy']) and np.all(actions < 2)
    d['action'] = actions


def answers(d, advice):
    return np.where(d['buy'] & (d['confidence'] < .75), advice, d['L'])


def summarize(seed, d):
    off = np.arange(T)-d['S'][:,None]
    paid = d['buy']
    windows = dict(before=(off >= -48) & (off < 0), early=(off >= 0) & (off < 16),
                   late=np.broadcast_to(np.arange(T) >= 144, paid.shape))
    rows, lines = [], []
    for j, world in enumerate(WORLDS):
        for k, mode in enumerate(MODES):
            role = old.address(d, bool(k))
            scores = {}
            for p, tag in enumerate(POLICIES):
                selected = d['action'][j,k,p] == role
                tip = np.where(selected, d['I'][j], d['C'][j])
                correct = answers(d, tip) == d['phase']
                row = dict(seed=seed, world=world, mode=mode, policy=tag,
                           paid=int(paid.sum()), paid_sensor=float((tip == d['phase'])[paid].mean()),
                           paid_final=float(correct[paid].mean()), accuracy=float(correct.mean()),
                           reward=float(correct.mean()-.15*paid.mean()),
                           rate_I=float(selected[paid].mean()),
                           **{key:float(selected[paid & mask].mean()) for key,mask in windows.items()})
                rows.append(row)
                scores[tag] = row
            baseline = .5*(scores['I']['reward']+scores['C']['reward'])
            for tag in NETS:
                row = scores[tag]
                line = dict(row, expected_coin=baseline, gain=row['reward']-baseline,
                            recovery=row['late']-row['early'],
                            **{'vs_'+key:row['reward']-s['reward'] for key,s in scores.items()})
                line['passed'] = bool(all(line[key] >= minimum for key,minimum in LIMITS.items()))
                lines.append(line)
    return rows, lines


def combine(lines):
    out = {}
    for world in WORLDS:
        out[world] = {}
        for mode in MODES:
            out[world][mode] = {}
            for net in NETS:
                data = [z for z in lines if (z['world'], z['mode'], z['policy']) == (world, mode, net)]
                assert tuple(z['seed'] for z in data) == SEEDS
                stats = {k:old.estimate([row[k] for row in data]) for k in data[0]
                         if k not in ('seed','world','mode','policy','paid','passed')}
                result = dict(estimates=stats)
                if world == 'clean' and mode == 'change':
                    lower = all(stats[k]['low'] > v for k,v in NULL.items())
                    passing = sum(z['passed'] for z in data)
                    result.update(passing=passing, lower_bounds=bool(lower), passed=bool(passing >= 10 and lower))
                if world == 'null':
                    result['warning'] = bool(abs(stats['gain']['mean']) > .003 or
                                             abs(stats['rate_I']['mean']-.5) > .05)
                out[world][mode][net] = result
    return out


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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

    keys = [879908] if smoke else list(SEEDS)
    rows, lines, provenance = [], [], []
    for i, seed in enumerate(keys):
        gate_id, old_id = prior.SEEDS[i], old.SEEDS[i]
        gate_file = old.PREV/'results'/f'weights_{gate_id}.npz'
        frozen_file = SIX/'results'/f'weights_{old_id}.npz'
        with np.load(gate_file, allow_pickle=False) as z:
            gate = prior.restore(z, 'agent')
        nets, state, hashes = train_pair(seed, gate, smoke)
        with np.load(frozen_file, allow_pickle=False) as z:
            nets['frozen'] = restore(z, 'select')
        d = worlds(old.generate(seed, gate, 300, 32 if smoke else 64), seed, 300)
        evaluate(d, nets)
        archive(f'weights_{seed}', state)
        archive(f'events_{seed}', d)
        provenance.append(dict(seed=seed, gate_seed=gate_id, gate_sha256=sha(gate_file),
                               frozen_seed=old_id, frozen_sha256=sha(frozen_file),
                               **hashes, evaluation=old.digest(d), model=old.digest(state)))
        report, per_net = summarize(seed, d)
        rows.extend(report)
        lines.extend(per_net)
        print(seed, 'verified' if check else 'complete', flush=True)
    prior.table(folder/'metrics.csv', rows, check)
    prior.table(folder/'lines.csv', lines, check)
    prior.table(folder/'inputs.csv', provenance, check)
    versions = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    threads=torch.get_num_threads(), machine=platform.machine(), seeds=keys,
                    time4_sha256=sha(old.PREV/'time4.py'), time6_sha256=sha(SIX/'time6.py'))
    result = combine(lines) if not smoke else dict(smoke=True)
    for name,value in [('versions', versions), ('summary', result)]:
        path = folder / (name+'.json')
        text = json.dumps(value, indent=2, allow_nan=False)+'\n'
        if check:
            assert path.read_text() == text
        else:
            with path.open('x') as out:
                out.write(text)
    if not smoke:
        print({name:x['passing'] for name,x in result['clean']['change'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    run(args.out, args.check, args.smoke)
