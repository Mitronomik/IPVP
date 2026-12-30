"""Reconstruct B-depth-26 training and Full trajectories from D0 without the simulation code."""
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
    fixture = previous/'results/models.npz'
    if sha256(fixture.read_bytes()).hexdigest()!='4a1ef42c3a2289b5453bb8221cb1974d2bf1dbcb0d0f704ecc6d3a9d0679d21e':
        raise ValueError('H25 models changed')
    with np.load(fixture,allow_pickle=False) as base25,np.load(results/'models.npz',allow_pickle=False) as fitted:
        for k in base25:
            if k.startswith('base_'):
                eq(base25[k],fitted[k])
            if k.startswith('gate_'):
                eq(base25[k],fitted['base_2_'+k[5:]])
        prior = base25['base_1_0_center'][8:12]
    with np.load(results/f'{seed}.npz',allow_pickle=False) as data:
        d = dict(data)
    count = np.zeros(5,int)
    train = seed<263100
    for i in range(32):
        def rng(t,k):
            return np.random.default_rng([seed,i,t,k])
        r = rng(0,2630)
        bit,rotation = r.integers(2),r.integers(4)
        other = (rotation+r.integers(1,4))%4
        schedules = np.array([[0,0,1,0,0,0,0,0],[0,0,1,1,1,1,1,1],[0,0,1,1,1,0,0,0]])
        schedule = schedules[r.integers(3)]
        direction = r.choice([-1,1]) if train else (1 if seed<263200 else -1)
        regimes = [r.integers(4)] if train else np.arange(4)
        flips = rng(0,2631).integers(2,size=(6,2))
        eq(flips,d['flips'][i])
        eq(d['direction'][i],direction)
        eq(d['regime'][i],regimes)
        schedules = np.tile(schedule,(len(regimes),1))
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
                packet = batch(t,300,40)
                now = code(rng(t,610),law[t],motor[t])
                eq(now,d['code'][i,branch,t])
                hist = np.zeros(12) if last is None else last
                extra = model.grow(3,rng(t,30),cap=9) if model.n<9 else None
                if extra is not None:
                    np.testing.assert_allclose(extra.forward(packet[0])[0],model.forward(packet[0])[0],atol=1.e-12,rtol=0.)
                trials = [model,deepcopy(model),extra,saved]
                bad = 1-regimes[branch]%2 if regimes[branch]<2 or t<3 else regimes[branch]%2
                assert bad==d['bad'][i,branch,t]
                available = [u for u,state in enumerate(trials) if state is not None]
                k = len(available)
                reference = [model.loss(batch(t,25,24*k)),model.loss(batch(t,26,16*k,True))]
                eq(reference,d['cf_check'][i,branch,t])
                count[3] += 1
                for a,child in enumerate(trials):
                    if child is None:
                        assert not d['valid'][key][a]
                        continue
                    if a in (1,2):
                        budget = 1200*child.n*(child.n+6)
                        consumed = sum(child.train(packet,.06) for _ in range(810000//budget))
                        assert d['mac'][key][a-1]==consumed
                    eq(packed(child),d['weights'][i,branch,t,a])
                    if a in (1,2) and 2 in available:
                        slot = (a-1)^flips[t,1]
                        pairloss = child.loss(batch(t,29,12*k)),child.loss(batch(t,30,8*k,True))
                        eq(pairloss,d['cf_duel'][i,branch,t,slot])
                        count[4] += 1
                    target = available[(available.index(a)+direction)%len(available)]
                    for sid in (0,1):
                        pair = target if sid==bad else a
                        for q,src in enumerate((17+2*sid,21+2*sid)):
                            losses = child.loss(batch(t,src,12)),child.loss(batch(t,src+1,8,True))
                            raw = d['first'][key] if q==0 else d['cf_repeat'][i,branch,t]
                            eq(losses,raw[sid,pair])
                    feat = np.r_[prior,model.n/9,float(last is not None),float(saved is not None),
                                 np.linalg.norm(hist-now),0. if backup is None else np.linalg.norm(backup-now),
                                 np.linalg.norm(now),np.linalg.norm(now[:4])]
                    np.testing.assert_allclose(feat,d['context'][key],atol=2e-13,rtol=0.)
                    pending.append((t,a,child,deepcopy(child)))
                    count[1] += 1
                choice = d['action'][key]
                if train:
                    ask = extra is not None and r.random()<.5
                    assert ask==(d['plan'][key]==4)
                if choice==3:
                    model,last,saved,backup = saved,backup,None,None
                elif choice in (1,2):
                    if choice==2:
                        saved,backup = model,last
                    model,last = trials[choice],now
                eq([model.loss(batch(t,27,24)),model.loss(batch(t,28,16,True))],d['feedback'][key])
                count[0] += 1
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
        raise SystemExit('python3 -B rebuild26.py CHOICE_DIR DEPTH25_DIR RESULTS')
    source,previous,results = [Path(s).resolve() for s in sys.argv[1:]]
    seeds = [s+i for s in (263001,263101,263201) for i in range(4)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        counts = list(pool.map(worker,[(source,previous,results,s) for s in seeds]))
    n,m,k,verified,paired = np.sum(counts,axis=0)
    print('384 starts. Training and Full reconstruction from D0 without H19, H21, H22 or H23/H24/H25 controller code.')
    print(n,'decisions,',m,'copies with matching weights and small tests,',k,'matched withheld loss vectors at h=0,1,2.')
    print(verified,'independent K checks matched, including shadow checks used only for diagnosis.')
    print(paired//2,'paired F/G checks reconstructed with exact slot order and identical input packets.')
    print('Feature tolerance 2e-13 absolute. Exact parameter and loss comparison.')
