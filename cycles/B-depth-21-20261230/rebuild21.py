"""Independently replay Full from D0 and per-series weights. No H19/H21 imports."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import sys
import numpy as np

ROT = np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]]])
eq = np.testing.assert_array_equal


def packed(model):
    weights = np.concatenate([a.ravel() for a in model.arrays()])
    return np.pad(weights,(0,230-weights.size))


def observe(model,batch,past,encoder):
    pred,h = model.forward(batch[0])
    h = h[:,1:]
    grad = (pred-batch[1])@model.C
    nodes = np.column_stack([model.A,model.C.T,model.b,h.mean((0,1)),h.std((0,1)),
                             (abs(h)>.8).mean((0,1)),abs(grad).mean((0,1)),(h*grad).mean((0,1))])
    hidden = np.tanh(nodes@encoder['a']+encoder['b'])
    z = np.tanh(hidden@encoder['self']+model.B@hidden@encoder['into']+
                model.B.T@hidden@encoder['out']+encoder['bias'])
    return np.r_[model.n/12,10*model.loss(batch),10*model.loss(past),
                 np.mean(abs(h)>.8),5*np.mean(batch[1]**2),z.mean(0)]


def code(r,law,motor):
    p = r.uniform(-.85,.85,(12,2))
    v = r.uniform(-.6,.6,(12,2))
    a = r.uniform(-1,1,(12,2))
    u = a@ROT[motor]
    if law:
        v = .45*v+.75*u+.24*p[:,::-1]
        y = np.tanh(1.05*p+.60*v+1.1*(p[:,::-1]*u)+.35*np.sin(4*p[:,::-1]+2*u))
    else:
        y = np.tanh(.55*p+.71*(.58*v+.55*u))
    d = y-p
    return np.r_[(a.T@d/4).ravel(),(p.T@d/4).ravel(),np.mean(d*d,axis=0),d.mean(0)]


def worker(args):
    source,results,seed = args
    base = source.parents[1]/'imports'
    path = base/'life-02/20261229/D-open/development/D-20261228-01'
    if sha256((path/'d0.py').read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
        raise ValueError('D0 source changed')
    sys.path.insert(0,str(path))
    import d0
    with np.load(base/'life-h19/20261230/results/models.npz',allow_pickle=False) as data:
        w = {k[7:]:data[k] for k in data if k.startswith('full_0_')}
    with np.load(results/f'{seed}.npz',allow_pickle=False) as data:
        d = dict(data)
    count = 0
    for i in range(32):
        def rng(t,k):
            return np.random.default_rng([seed,i,t,k])
        law,motor = d['law'][i],d['motor'][i]
        def batch(t,k,n,old=False):
            x,y = d0.world(rng(t,k),n,0 if old else law[t])
            if not old:
                x[...,2:] = x[...,2:]@ROT[motor[t]].T
            return x,y
        model = d0.RNN.new(3+3*(i%2),rng(0,0))
        initial = [batch(0,100+j,40,True) for j in range((12,160)[(i//2)%2])]
        for b in initial:
            model.train(b,.06)
        eq(packed(model),d['start'][i])
        memory,last = initial[-4:],np.zeros(12)
        for t in range(4):
            x = d['x'][i,t,0]
            z = observe(model,batch(t,11,24),batch(t,12,16,True),w)
            np.testing.assert_allclose(z,np.r_[x[:5],x[-8:]],rtol=0.,atol=2.e-14)
            current = code(rng(t,610),law[t],motor[t])
            eq(np.r_[current,last],x[5:29])
            new = [batch(t,300+j,40) for j in range(4)]
            exams = [(batch(t,400+j,96),batch(t,500+j,96,True)) for j in range(4)]
            children = []
            for a in range(3 if model.n==9 else 5):
                child = deepcopy(model) if a<3 else model.grow(3,rng(t,30))
                data = new if a in (2,4) else memory
                for j,(test,past) in enumerate(exams):
                    mac = 12000 if j==0 else 0
                    steps = 0
                    if a:
                        while mac+1200*child.n*(child.n+6)<=810000:
                            mac += child.train(data[j],.06)
                            steps += 1
                    eq([child.loss(test),child.loss(past),mac,steps],d['book'][i,t,a,j])
                eq(packed(child),d['ends'][i,t,a])
                children.append(child)
                count += 1
            index = d['action'][i,t,0]
            model = children[index]
            if index in (2,4):
                memory,last = new,current
    return count


if __name__=='__main__':
    source,results = [Path(s).resolve() for s in sys.argv[1:]]
    seeds = [s+i for s in (213101,213201) for i in range(4)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        counts = list(pool.map(worker,[(source,results,s) for s in seeds]))
    print('256 starts. Full pre-decision state, graph outputs and memory checked on 1024 decisions.')
    print(sum(counts),'alternatives with matching D0 endpoints and',4*sum(counts),'generation records.')
