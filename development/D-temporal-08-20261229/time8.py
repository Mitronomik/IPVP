"""D-temporal-08. Equal-marginal sensors with complementary utility by confidence."""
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
SEVEN = ROOT/'D-temporal-07-20261229'
if not SEVEN.exists():
    SEVEN = ROOT/'time7'
sys.path.insert(0, str(SEVEN))
import time7 as prev
old, prior, SIX, T = prev.old, prev.prior, prev.SIX, prev.T

SEEDS = tuple(range(880801, 880814))
WORLDS = ('matched','null')
MODES = ('stable','change')
NETS = ('full','blind','hidden')
POLICIES = NETS+('rule','low','coin','A','B')
LIMITS = dict(gain=.005, vs_blind=.005, before=.60, late=.60, recovery=.15)
NULL = dict(gain=0., vs_blind=0., before=.50, late=.50, recovery=0.)
CROSS = ('00','01','10','11')


def worlds(seed, gate, stage, n):
    d = old.generate(seed, gate, stage, n)
    truth, L, buy = d['phase'], d['L'], d['buy']
    shape = n//16, 16, T
    rng = prior.rng(seed,stage+4)
    reference = (d['I'] != truth).reshape(shape)
    # Eight paid (or unpaid) cells split according to L's correctness.
    # Within each stratum, keep the same number of errors and change their placement.
    strata = (2*buy + (L == truth)).reshape(shape)
    low = d['confidence'] < .75

    def sensor(priority):
        score = rng.random(shape) + priority.reshape(shape)
        miss = np.zeros(shape,bool)
        for k in range(4):
            which = strata == k
            quota = (reference & which).sum(1,keepdims=True)
            rank = np.where(which,score,4.).argsort(1).argsort(1)
            miss |= rank < quota
        rel = (L-truth) % 4
        wrong = rng.integers(1,4,truth.shape,dtype=np.int8)
        pair = rng.integers(1,3,truth.shape,dtype=np.int8)
        wrong = np.where(rel==0,wrong,pair+(pair >= rel))
        return np.where(miss.reshape(truth.shape),(truth+wrong)%4,truth).astype('int8')

    empty = np.zeros_like(low)
    A = np.stack([sensor(low),sensor(empty)])
    B = np.stack([sensor(~low),sensor(empty)])
    for z in (A,B):
        assert not ((z==L)&(L!=truth)).any()
        for subset in (buy,~buy):
            assert np.all(((z==truth)&subset).reshape(2,*shape).sum(2)==6)
            a,b = [((q!=L)&subset).reshape(2,*shape).sum(2) for q in (A,B)]
            np.testing.assert_array_equal(a,b)
    if stage == 300:
        p = prev.worlds(d,seed,stage)
        d.update(I=p['I'][:2],C=p['C'][:2])
    return dict(d,A=A,B=B)


class Memory:
    def __init__(self,n,blind=False):
        self.blind = blind
        self.past = np.full((n,32),16,np.int8)
        self.counts = np.zeros((n,17,3),np.int16)

    def read(self,i):
        c = self.counts[i,:16].reshape(-1,2,8,3)
        return (c.transpose(0,1,3,2)/old.SCALE).reshape(-1,2,24)

    def rule(self,i,coin,low):
        z = self.counts[i,:16,1].reshape(-1,2,8).astype(int)
        if low:
            a,b = 1+z[:,:,6:].sum(2), 2+z[:,:,4:].sum(2)
        else:
            a,b = 1+z[:,:,::2].sum(2), 2+z.sum(2)
        diff = a[:,1]*b[:,0]-a[:,0]*b[:,1]
        return np.where(diff==0,coin,diff>0).astype('int8')

    def push(self,i,addr,tip,L,truth,low):
        token = 8*addr + (tip==L) + 2*(tip==truth) + 4*(low & (not self.blind))
        for j,width in enumerate(old.WIDTHS):
            self.counts[i,self.past[i,-width],j] -= 1
            self.counts[i,token,j] += 1
        self.past[i,:-1] = self.past[i,1:]
        self.past[i,-1] = token


def network():
    return nn.Sequential(nn.Linear(48,24),nn.Tanh(),nn.Linear(24,12),
                         nn.Tanh(),nn.Linear(12,1))


def sample(d, blind):
    role = old.address(d,True)
    mem = Memory(len(role),blind)
    data = []
    for t in range(T):
        i = np.flatnonzero(d['buy'][:,t])
        a = d['coin'][i,t]
        past = old.order_inputs(mem.read(i),a)
        obs = np.where(a==role[i,t],d['A'][0,i,t],d['B'][0,i,t])
        L,truth = d['L'][i,t],d['phase'][i,t]
        low = d['confidence'][i,t] < .75
        data.append((past,(np.where(low,obs,L)==truth)[:,None]))
        mem.push(i,a,obs,L,truth,low)
    return tuple(np.vstack(q) for q in zip(*data))


def train_pair(seed, gate, smoke):
    d = worlds(seed, gate, 200, 32 if smoke else 384)
    hashes = dict(training_stream=old.digest(d))
    state, models = {}, {}
    batches = prior.rng(seed, 402).integers(d['buy'].sum(), size=(20 if smoke else 1000, 512))
    for j, tag in enumerate(NETS[:2]):
        x, y = sample(d, j==1)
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


@torch.no_grad()
def select(net, x, tie):
    y = np.vstack([x.reshape(-1,48),x[:,::-1].reshape(-1,48)])
    a,b = net(torch.from_numpy(y)).numpy().reshape(2,-1)
    return np.where(a==b,tie,b>a).astype('int8')


def roll(d, policy, net=None):
    n = len(d['buy'])
    w,m = len(WORLDS),len(MODES)
    role = np.stack([old.address(d,change) for change in (False,True)])
    out = np.full((w,m,n,T),-1,np.int8)
    memory = Memory(w*m*n,policy in ('blind','hidden'))
    for t in range(T):
        paid = np.flatnonzero(d['buy'][:,t])
        i = (paid[None,:]+n*np.arange(w*m)[:,None]).ravel()
        tie = np.tile(d['coin'][paid,t],w*m)
        if policy in NETS:
            a = select(net,memory.read(i),tie)
        elif policy in ('rule','low'):
            a = memory.rule(i,tie,policy=='low')
        elif policy=='coin':
            a = tie
        elif policy in ('A','B'):
            a = np.tile((role[:,paid,t]^int(policy=='B')).ravel(),w)
        else:
            raise ValueError(policy)
        a3 = a.reshape(w,m,-1)
        out[:,:,paid,t] = a3
        if policy in NETS+('rule','low'):
            obs = np.where(a3==role[:,paid,t],d['A'][:,None,paid,t],d['B'][:,None,paid,t])
            L,truth,low = [np.tile(field[paid,t],w*m) for field in
                           (d['L'],d['phase'],d['confidence']<.75)]
            memory.push(i,a,obs.ravel(),L,truth,low)
    return out


def crossover(d, frozen):
    # Old memory API with four outcomes per address and 3 worlds per run.
    # Evaluate two triples to get four allocations and verify shared conditions.
    out = []
    for i in (0,1):
        fields = dict(d,I=d['I'][[i,i,i]],C=d['C'][[0,1,1]])
        y = prev.roll(fields,'frozen',frozen)
        assert np.array_equal(y[1],y[2])
        out.extend(y[:2,1])
    d['cross'] = np.stack(out)


def crossed(seed,d):
    sel = old.address(d,True)
    paid = d['buy']
    row = dict(seed=seed)
    for code,choice in zip(CROSS,d['cross']):
        i,c = map(int,code)
        use = choice == sel
        tip = np.where(use,d['I'][i],d['C'][c])
        final = prev.answers(d,tip)==d['phase']
        row['reward_'+code] = final.mean()-.15*paid.mean()
        row['late_'+code] = use[:,144:][paid[:,144:]].mean()
    for x,y in [('01','00'),('01','10'),('10','00')]:
        row['diff_'+x+'_'+y] = row['reward_'+x]-row['reward_'+y]
    return row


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
                tip = np.where(selected, d['A'][j], d['B'][j])
                correct = answers(d, tip) == d['phase']
                row = dict(seed=seed, world=world, mode=mode, policy=tag,
                           paid=int(paid.sum()), paid_sensor=float((tip == d['phase'])[paid].mean()),
                           paid_final=float(correct[paid].mean()), accuracy=float(correct.mean()),
                           reward=float(correct.mean()-.15*paid.mean()),
                           rate_A=float(selected[paid].mean()),
                           **{key:float(selected[paid & mask].mean()) for key,mask in windows.items()})
                rows.append(row)
                scores[tag] = row
            baseline = .5*(scores['A']['reward']+scores['B']['reward'])
            for tag in NETS:
                row = scores[tag]
                line = dict(row, expected_coin=baseline, gain=row['reward']-baseline,
                            recovery=row['late']-row['early'],
                            **{'vs_'+key:row['reward']-s['reward'] for key,s in scores.items()})
                line['passed'] = bool(all(line[key] >= minimum for key,minimum in LIMITS.items()))
                lines.append(line)
    return rows, lines


def combine(lines, crosses):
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
                if world == 'matched' and mode == 'change':
                    lower = all(stats[k]['low'] > v for k,v in NULL.items())
                    passing = sum(z['passed'] for z in data)
                    result.update(passing=passing, lower_bounds=bool(lower), passed=bool(passing >= 10 and lower))
                if world == 'null':
                    result['warning'] = bool(abs(stats['gain']['mean']) > .003 or
                                             abs(stats['rate_A']['mean']-.5) > .05)
                out[world][mode][net] = result
    stats = {k:old.estimate([row[k] for row in crosses]) for k in crosses[0] if k!='seed'}
    passed = all(stats[k]['low'] > 0 for k in ('diff_01_00','diff_01_10'))
    out['cross'] = dict(estimates=stats,passed=bool(passed))
    net = out['matched']['change']['full']
    out['primary'] = net['passed'] and not any(out['null'][mode]['full']['warning'] for mode in MODES)
    out['beats_low'] = bool(net['estimates']['vs_low']['low'] > 0)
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

    keys = [889908] if smoke else list(SEEDS)
    rows, lines, provenance, crosses = [], [], [], []
    for i, seed in enumerate(keys):
        gate_id, old_id = prior.SEEDS[i], old.SEEDS[i]
        gate_file = old.PREV/'results'/f'weights_{gate_id}.npz'
        frozen_file = SIX/'results'/f'weights_{old_id}.npz'
        with np.load(gate_file, allow_pickle=False) as z:
            gate = prior.restore(z, 'agent')
        nets, state, hashes = train_pair(seed, gate, smoke)
        with np.load(frozen_file, allow_pickle=False) as z:
            frozen = prev.restore(z, 'select')
        d = worlds(seed, gate, 300, 32 if smoke else 64)
        nets['hidden'] = nets['full']
        crossover(d,frozen)
        crosses.append(crossed(seed,d))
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
                    time4_sha256=sha(old.PREV/'time4.py'), time6_sha256=sha(SIX/'time6.py'),
                    time7_sha256=sha(SEVEN/'time7.py'))
    prior.table(folder/'cross.csv', crosses, check)
    result = combine(lines,crosses) if not smoke else dict(smoke=True)
    for name,value in [('versions', versions), ('summary', result)]:
        path = folder / (name+'.json')
        text = json.dumps(value, indent=2, allow_nan=False)+'\n'
        if check:
            assert path.read_text() == text
        else:
            with path.open('x') as out:
                out.write(text)
    if not smoke:
        print({name:x['passing'] for name,x in result['matched']['change'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    run(args.out, args.check, args.smoke)
