"""Rebuild first forks from D0 primitives and the registered random streams.

No imports from H17 experiments. D0 supplies world generation, initialization and
the clipped gradient step. This checker independently implements growth, forward
evaluation, trial, inheritance, schedule and accounting.
"""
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


def fork(d0,seed,line,law,first,direct,selected):
    def rng(clock,key):
        return np.random.default_rng([seed,line,clock,key])
    def sample(key,n,clock=0,rule=law):
        return d0.world(rng(clock,key),n,rule)
    assert rng(0,1).integers(2)==law
    small = d0.RNN.new(3 if line%2==0 else 6,rng(0,0))
    for k in range(100,112):
        small.train(sample(k,40,rule=0),.06)
    pair = (small,expanded(d0,small,rng(0,30)))
    train,valid,old = sample(50,16),sample(51,24),sample(52,16,rule=0)
    gaps = dict(invariance=np.max(np.abs(forward(pair[0],valid[0])-forward(pair[1],valid[0]))),
                exam=0.)
    trial = deepcopy(pair)
    measurements = [error(small,valid)]
    cost = 240*(small.n**2+6*small.n)
    for model in trial:
        cost += model.train(train,.06)+model.train(train,.06)
        cost += 400*(model.n**2+6*model.n)
        measurements.extend((error(model,valid),error(model,old)))
    _,fc,fo,gc,go = measurements
    winner = int((4*fc+fo)>(4*gc+go))
    assert winner==selected
    # Matched working data and exams on each horizon.
    batches = [(sample(10,40,clock),sample(20,96,clock),sample(21,96,clock,0))
               for clock in (0,11,12,13)]
    actual = []
    steps = 0
    for stage in range(3):
        work = deepcopy(trial if stage==2 else pair)
        for action,net in enumerate(work):
            unit = 1200*(net.n**2+6*net.n)
            for g,(batch,test,previous) in enumerate(batches):
                amount = (12000+(0 if stage==0 else cost)) if g==0 else 0
                count = 0
                while amount+unit<=810000:
                    amount += net.train(batch,.06)
                    count += 1
                steps += count
                tick = first[stage,action,g]
                assert (amount+120000,count)==tuple(tick[2:])
                diff = np.abs(tick[:2]-[error(net,test),error(net,previous)])
                gaps['exam'] = max(gaps['exam'],np.max(diff))
                if g==0 and action==(winner if stage else direct):
                    actual.append(packed(net))
    assert len(actual)==3 and max(gaps.values())<1.e-12
    return packed(small),np.array(measurements),np.stack(actual),gaps,steps


def physical(d0,path,part):
    with np.load(path/(part+'.npz'),allow_pickle=False) as z:
        seeds,law,first,log = z['seeds'],z['law'],z['first'],z['log']
    with np.load(path/(part+'-weights.npz'),allow_pickle=False) as z:
        snapshots,deployed,hashes = z['start'],z['full'],z['hashes']
    with np.load(path/(part+'-signals.npz'),allow_pickle=False) as z:
        trial = z['trial']
    start = 171101 if part=='test' else 171201
    assert len(seeds)==128 and first.shape==(128,3,2,4,4)
    assert np.isfinite(first).all() and (first>=0).all()
    maxerr = dict(invariance=0.,trial=0.,exam=0.)
    updates = 0
    for i,ids in enumerate(seeds):
        assert tuple(ids)==(start+i//32,i%32)
        direct = int(log[i,6,0,3])
        selected = int(log[i,0,0,3])
        assert log[i,1,0,3]==selected and log[i,6,0,2]==direct
        init,obs,weights,delta,count = fork(d0,*ids,law[i,0],first[i],direct,selected)
        np.testing.assert_array_equal(init,snapshots[i])
        np.testing.assert_array_equal(weights[2],deployed[i,0])
        for branch,mode in enumerate((6,1,0)):
            act = selected if branch else direct
            rec = first[i,branch,act,0]
            row = log[i,mode,0]
            assert rec[2]==row[11]+12000-row[15] and rec[3]==row[12]
            np.testing.assert_allclose(rec[:2],row[9:11],rtol=0,atol=1.e-12)
            assert sha256(weights[branch].tobytes()).digest()==hashes[i,mode,0].tobytes()
        np.testing.assert_array_equal(trial[i,0,0],trial[i,1,0])
        delta['trial'] = np.max(np.abs(trial[i,0,0]-obs))
        assert delta['trial']<=1.e-12
        for key in delta:
            maxerr[key] = max(maxerr[key],float(delta[key]))
        updates += count
        if i%32==31:
            print(part,'series',i//32+1,'verified',flush=True)
    print(part,'128 snapshots, 128 trial choices, 384 deployment hashes and 128 full weights matched')
    print(part,updates,'working updates, 3072 continuation budgets and 6144 MSEs checked')
    print(part,'maximum absolute gaps',maxerr)


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:
        raise SystemExit('python3 -B replay_states.py LIFE_RESULTS D0_PY')
    path = Path(sys.argv[1])
    d0 = simulator(Path(sys.argv[2]))
    for part in ('test','confirm'):
        physical(d0,path,part)
    print('PASS. D0 world, initialization and gradient update shared. Error tolerance 1e-12.')
