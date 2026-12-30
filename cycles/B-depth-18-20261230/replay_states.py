"""Independent sampled replay of H18. Uses shared D0 primitives and the recorded choices."""
from copy import deepcopy
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
import numpy as np


def simulator(path):
    if sha256(path.read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
        raise ValueError('Different D0 implementation')
    spec = importlib.util.spec_from_file_location('d0_audit',path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def forward(net,xs):
    result = np.empty((*xs.shape[:2],2))
    h = np.zeros((net.n,len(xs)))
    for j in range(xs.shape[1]):
        h = np.tanh(net.A @ xs[:,j].T + net.B @ h + net.b[:,None])
        result[:,j] = (net.C @ h).T + net.c
    return result


def error(net,sample):
    delta = forward(net,sample[0])-sample[1]
    return np.sum(delta**2)/delta.size


def expanded(d0,net,rng):
    n = net.n
    bigger = d0.RNN.new(n+3,rng)
    bigger.A[:n] = net.A
    bigger.B[:n] = np.pad(net.B,((0,0),(0,3)))
    bigger.b[:n] = net.b
    bigger.C = np.pad(net.C,((0,0),(0,3)))
    bigger.c[:] = net.c
    return bigger


def packed(net):
    values = np.concatenate([p.ravel() for p in (net.A,net.B,net.C,net.b,net.c)])
    return np.pad(values,(0,230-len(values)))


def rebuild(d0, seed, line, laws, journal, panel, start, full, probes):
    """Replay a lineage from initialization. The historical action only selects the next parent."""
    def rng(t, key):
        return np.random.default_rng([seed, line, t, key])

    def batch(t, key, count, old=False):
        return d0.world(rng(t,key), count, 0 if old else int(laws[t]))

    parent = d0.RNN.new(6 if line % 2 else 3, rng(0,0))
    warm = 160 if line & 2 else 12
    for j in range(warm):
        parent.train(batch(0,100+j,40,True), .06)
    np.testing.assert_array_equal(packed(parent), start)
    flip = int(rng(0,2).integers(2))
    order = int(rng(0,1).integers(2))
    expected = [flip, flip^order, 1-flip, 1-(flip^order)]
    np.testing.assert_array_equal(laws, expected)
    totals = dict(starts=1, warm_steps=warm, mutations=0, probe_steps=0, deployments=0,
                  work_steps=0, generations=0)
    gaps = dict(invariance=0., mse=0., observation=0., probe=0.)
    progress = 0.
    for t in range(4):
        route,act,n,post = map(int,journal[t,:4])
        assert n == parent.n and post == n+3*act
        current_check, old_check = batch(t,11,24), batch(t,12,16,True)
        before = error(parent,current_check), error(parent,old_check)
        err = np.abs(journal[t,7:10]-[*before, progress]).max()
        gaps['observation'] = max(gaps['observation'],float(err))
        direct = [parent]
        trial = []
        bill = 0
        if n < 9:
            direct.append(expanded(d0,parent,rng(t,30)))
            valid, previous = batch(t,51,24), batch(t,52,16,True)
            x = valid[0]
            gap = np.abs(forward(parent,x)-forward(direct[1],x)).max()
            gaps['invariance'] = max(gaps['invariance'],float(gap))
            totals['mutations'] += 1
            trial = deepcopy(direct)
            bill = 10*24*n*(n+6)
            data = batch(t,50,16)
            for net, steps in zip(trial, (5 if n == 3 else 4, 2)):
                for _ in range(steps):
                    bill += net.train(data,.06)
                bill += 10*(24+16)*net.n*(net.n+6)
                totals['probe_steps'] += steps
            if route == 2:
                values = [error(parent,valid)]
                for copy in trial:
                    values.extend((error(copy,valid),error(copy,previous)))
                gaps['probe'] = max(gaps['probe'],float(np.abs(probes[t]-values).max()))
        if route != 2:
            assert not probes[t].any()
        assert journal[t,5] == (bill if route == 2 else 0)
        blocks = [(batch(t,300+h,40),batch(t,400+h,96),batch(t,500+h,96,True)) for h in range(4)]
        successor = None
        for paid, pair in enumerate([direct,trial]):
            for choice, net in enumerate(pair):
                unit = 1200*net.n*(net.n+6)
                for h, (work,current,old) in enumerate(blocks):
                    cost, updates = (0 if h else 12000 + paid*bill), 0
                    while cost + unit <= 810000:
                        cost += net.train(work,.06)
                        updates += 1
                    target = panel[t,paid,choice,h]
                    assert tuple(target[2:]) == (cost,updates)
                    gap = np.abs(target[:2]-[error(net,current),error(net,old)]).max()
                    assert gap <= 1.e-12
                    gaps['mse'] = max(gaps['mse'],float(gap))
                    totals['work_steps'] += updates
                    totals['generations'] += 1
                if (paid,choice) == (int(route == 2),act):
                    successor = net
        assert successor is not None
        np.testing.assert_array_equal(packed(successor), full[t])
        totals['deployments'] += 1
        progress = ((before[0]-error(successor,current_check))*4
                    + before[1]-error(successor,old_check))/5
        parent = successor
    assert max(gaps.values()) <= 1.e-12
    return totals, gaps


def physical(d0, root, part):
    with np.load(root/f'{part}.npz', allow_pickle=False) as z:
        ids, laws, panel = z['seeds'], z['law'], z['panel']
        idx = z['modes'].tolist().index('full')
        journal = z['log'][:,idx]
    with np.load(root/f'{part}-signals.npz', allow_pickle=False) as z:
        probes = z['trial'][:,idx]
    assert probes.shape == (128,4,5) and np.isfinite(probes).all()
    with np.load(root/f'{part}-weights.npz', allow_pickle=False) as z:
        start, full = z['start'], z['full']
    assert start.shape == (128,230) and full.shape == (128,4,230)
    assert panel.shape == (128,4,2,2,4,4) and journal.shape == (128,4,10)
    assert np.isfinite(panel).all() and (panel >= 0).all()
    base = 181101 if part == 'test' else 181201
    count, maxerr = {}, {}
    for series in range(4):
        for number in range(8*series, 8*series+4):
            i = 32*series + number
            assert tuple(ids[i]) == (base+series,number)
            totals, gaps = rebuild(d0, base+series, number, laws[i], journal[i],
                                   panel[i], start[i], full[i], probes[i])
            for k, v in totals.items():
                count[k] = count.get(k,0) + v
            for k, v in gaps.items():
                maxerr[k] = max(maxerr.get(k,0.),v)
        print(part, base+series, 'lines', 8*series, 'through', 8*series+3, 'verified', flush=True)
    print(part, 'exact snapshots and replay counts', count)
    print(part, 'maximum absolute differences', maxerr)


if __name__ == '__main__':
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit('python3 -B replay_states.py LIFE_RESULTS D0_PY')
    root = Path(sys.argv[1])
    d0 = simulator(Path(sys.argv[2]))
    for part in ('test','confirm'):
        physical(d0,root,part)
    print('PASS. D0 world, initialization and gradient update shared. Error tolerance 1e-12.')
