"""Full replay using D0 only, with the B-depth-21 audit observer and calibration."""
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
    return np.pad(weights,(0,146-weights.size))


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
    source,previous,results,seed = args
    base = source.parents[1]/'imports'
    path = base/'life-02/20261229/D-open/development/D-20261228-01'
    if sha256((path/'d0.py').read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
        raise ValueError('D0 source changed')
    sys.path.insert(0,str(path))
    import d0
    with np.load(base/'life-h19/20261230/results/models.npz',allow_pickle=False) as data:
        w = {k[7:]:data[k] for k in data if k.startswith('full_0_')}
    with np.load(previous/'results/training.npz',allow_pickle=False) as data:
        v = {k[5:]:data[k] for k in data if k.startswith('full_')}
    with np.load(results/f'{seed}.npz',allow_pickle=False) as data:
        d = dict(data)
    count = np.zeros(4,int)
    train = seed<243100
    for i in range(32):
        def rng(t,k):
            return np.random.default_rng([seed,i,t,k])
        r = rng(0,2430)
        bit,rotation = r.integers(2),r.integers(4)
        other = (rotation+r.integers(1,4))%4
        schedules = np.array([[0,0,1,0,0,0,0,0],[0,0,1,1,1,1,1,1],[0,0,1,1,1,0,0,0]])
        if train:
            schedules = schedules[[r.integers(3)]]
        eq(schedules^bit,d['law'][i])
        eq(np.where(schedules,other,rotation),d['motor'][i])
        start = d0.RNN.new(3+3*(i%2),rng(0,0))
        for j in range((12,160)[(i//2)%2]):
            start.train(d0.world(rng(0,100+j),40,0),.06)
        eq(packed(start),d['start'][i])
        for branch,world in enumerate(schedules):
            law,motor = world^bit,np.where(world,other,rotation)
            def batch(t,k,n,old=False):
                x,y = d0.world(rng(t,k),n,0 if old else law[t])
                if not old:
                    x[...,2:] = x[...,2:]@ROT[motor[t]].T
                return x,y
            model,saved = start,None
            last,backup = None,None
            pending = []
            for t in range(6):
                key = (i,branch,t,0)
                data,old = batch(t,11,24),batch(t,12,16,True)
                now = code(rng(t,610),law[t],motor[t])
                eq(now,d['code'][i,branch,t])
                hist = np.zeros(12) if last is None else last
                g = observe(model,data,old,w)
                z = (np.r_[g[:5],now,hist,float(last is not None),g[5:]]-v['center'])/v['scale']
                prior = (np.tanh(z@v['a']+v['b'])@v['c']+v['d'])*v['sd']+v['mu']
                np.testing.assert_allclose(prior,d['prior'][key],atol=2e-13,rtol=0.)
                extra = model.grow(3,rng(t,30),cap=9) if model.n<9 else None
                if extra is not None:
                    np.testing.assert_allclose(extra.forward(data[0])[0],model.forward(data[0])[0],atol=1.e-12,rtol=0.)
                trials = [model,deepcopy(model),extra,saved]
                packet = batch(t,300,40)
                reference = np.array([model.loss(data),model.loss(old)])
                for a,child in enumerate(trials):
                    if child is None:
                        assert not d['valid'][key][a]
                        continue
                    if a in (1,2):
                        budget = 1200*child.n*(child.n+6)
                        consumed = sum(child.train(packet,.06) for _ in range(810000//budget))
                        assert d['mac'][key][a-1]==consumed
                    eq(packed(child),d['weights'][i,branch,t,a])
                    small = np.array([child.loss(data),child.loss(old)])
                    bad = int(bool(i&4)!=bool(i&8 and t>=3))
                    assert bad==d['bad'][i,branch,t]
                    available = [u for u,state in enumerate(trials) if state is not None]
                    target = available[(available.index(a)+1)%len(available)]
                    second = [child.loss(batch(t,13,24)),child.loss(batch(t,14,16,True))]
                    for sid,reading in enumerate((small,second)):
                        eq(reading,d['reports'][key][sid,target if sid==bad else a])
                    feat = np.r_[small-reference,child.n/9,float(a==1),float(a==2),float(a==3),
                                 reference,prior,model.n/9,float(last is not None),float(saved is not None),
                                 np.linalg.norm(hist-now),0. if backup is None else np.linalg.norm(backup-now),
                                 np.linalg.norm(now),np.linalg.norm(now[:4])]
                    np.testing.assert_allclose(feat[8:],d['context'][key],atol=2e-13,rtol=0.)
                    pending.append((t,a,child,deepcopy(child)))
                    count[1] += 1
                choice = d['action'][key]
                if train:
                    probs = np.array([.15,.45,.25,.15])*[x is not None for x in trials]
                    if i<16 and t<3:
                        assert choice==(1,1,2)[t]
                    else:
                        assert choice==r.choice(4,p=probs/probs.sum())
                if choice==3:
                    model,last,saved,backup = saved,backup,None,None
                elif choice in (1,2):
                    if choice==2:
                        saved,backup = model,last
                    model,last = trials[choice],now
                eq([model.loss(batch(t,15,24)),model.loss(batch(t,16,16,True))],d['feedback'][key])
                count[0] += 1
            if not train:
                # A separate replay of all proposed states of Challenge. This
                # verifies both costs used to define damage and the parent
                # actually offered after intervening F steps.
                parent,protected = start,None
                for t in range(6):
                    grow = parent.grow(3,rng(t,30),cap=9) if parent.n<9 else None
                    states = [parent,deepcopy(parent),grow,protected]
                    packet = batch(t,300,40)
                    exam,past = batch(t,400,96),batch(t,500,96,True)
                    for a,net in enumerate(states):
                        if net is None:
                            assert np.isnan(d['trial'][i,branch,t,a]).all()
                            continue
                        if a in (1,2):
                            for _ in range(810000//(1200*net.n*(net.n+6))):
                                net.train(packet,.06)
                        eq([net.loss(exam),net.loss(past)],d['trial'][i,branch,t,a])
                        count[3] += 1
                    index = d['action'][i,branch,t,9]
                    if index==2:
                        protected = parent
                    elif index==3:
                        protected = None
                    parent = states[index]
                    digest = sha256(packed(parent).astype('<f8').tobytes()).digest()
                    assert digest==d['after'][i,branch,t,9].tobytes()
            # Withheld training and Full observations are replayed after all decisions.
            for j in range(8):
                exam,past = batch(j,400,96),batch(j,500,96,True)
                packet = batch(j,300,40)
                for t,a,fixed,learning in pending:
                    if not 0<=j-t<3:
                        continue
                    if j>t:
                        price = 1200*learning.n*(learning.n+6)
                        consumed = sum(learning.train(packet,.06) for _ in range(810000//price))
                        assert consumed==d['follow_mac'][i,branch,t,a,j-t-1]
                        raw = packed(learning).astype('<f8').tobytes()
                        assert sha256(raw).digest()==d['follow_hash'][i,branch,t,a,j-t-1].tobytes()
                    eq([learning.loss(exam),learning.loss(past)],d['truth'][i,branch,t,a,j-t])
                    count[2] += 1
    return count


if __name__=='__main__':
    if len(sys.argv)!=4 or not __debug__:
        raise SystemExit('python3 -B rebuild24.py CHOICE_DIR DEPTH21_DIR RESULTS')
    source,previous,results = [Path(s).resolve() for s in sys.argv[1:]]
    seeds = [s+i for s in (243001,243101,243201) for i in range(4)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        counts = list(pool.map(worker,[(source,previous,results,s) for s in seeds]))
    n,m,k,challenge = np.sum(counts,axis=0)
    print('384 starts. Training and Full reconstruction from D0 without H19, H21, H22 or H23/H24 controller code.')
    print(n,'decisions,',m,'copies with matching weights and small tests,',k,'matched withheld loss vectors at h=0,1,2.')
    print(challenge,'Challenge copies checked, including the forced growth and its F control.')
    print('Feature tolerance 2e-13 absolute. Exact parameter and loss comparison.')
