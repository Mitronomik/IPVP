"""IPVP B-depth-23. Matched D0 rollouts, two supervised targets and a protected ancestor."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

ACTIONS = ('K','F','G','P')
MODES = ('full','frozen','nogrow','norollback','K','F','threshold','challenge','blocked')
WORLDS = np.array([[0,0,1,0,0,0],[0,0,1,1,1,1],[0,0,1,1,1,0]])
FEE = .00025
SEEDS = (232001,232002,232003)
PARTS = dict(train=233001,test=233101,confirm=233201)
VERSION = '63c3dc4d59e2e002ad2f3c9bb2881a3d4c124b16'
PIN = '11ec34a47880cd34a46152c213e138bd75ad56f2737fbd5c076ad9551e040bb2'


def setup(choice,pre,old):
    global B,E
    if sha256((old/'depth22.py').read_bytes()).hexdigest()!=PIN:
        raise ValueError('depth22.py')
    sys.path.insert(0,str(old))
    import depth22 as b
    b.setup(choice,pre)
    B,E = b,b.ENV


def advance(active,last,checkpoint,offers,a,t):
    if a==0:
        return active,last,checkpoint
    if a==1:
        return offers[1],t,checkpoint
    if a==2:
        return offers[2],t,(active,last)
    if a!=3 or checkpoint is None:
        raise ValueError('Invalid action')
    return checkpoint[0],checkpoint[1],None


def choose(mode,t,pred,small,valid,threshold):
    legal = valid.copy()
    if mode=='K':
        return 0
    if mode=='F':
        return 1
    if mode=='nogrow':
        legal[2] = False
    if mode in ('norollback','blocked'):
        legal[3] = False
    if mode in ('challenge','blocked') and t<3:
        return (1,1,2)[t]
    if mode=='threshold':
        score = -B.weighted(small)-threshold*(np.arange(4)>0)
    else:
        score = pred[int(mode=='frozen'),:,:min(6-t,3)].sum(1)-FEE*(np.arange(4)>0)
    return int(np.where(legal,score,-np.inf).argmax())


def charge(d):
    mac = d['mac']
    paid = mac.sum((0,1,2,4))
    rejected = (mac*(d['action'][...,None]!=np.array([1,2]))).sum((0,1,2,4))
    names = MODES if len(paid)>1 else ('explore',)
    return dict(train_mac=dict(zip(names,paid.tolist())),discarded_mac=dict(zip(names,rejected.tolist())),
                continuation_mac=int(d['follow_mac'].sum()))


def line(args):
    ids,models,threshold = args
    train = models is None
    e = E.Env(ids)
    r = e.rng(0,2330)
    law = int(r.integers(2))
    motor = int(r.integers(4))
    turns = np.array([motor,(motor+int(r.integers(1,4)))%4])
    worlds = [WORLDS[int(r.integers(3))]] if train else WORLDS
    cache,checks,follow,branches = {},{},{},[]
    for world in worlds:
        e.law = world^law
        e.motor = turns[world]
        e.sample.cache_clear()
        def key(net,t):
            return (t,int(world[t]),B.fingerprint(net).tobytes())
        def exam(net,t):
            tag = key(net,t)
            if tag not in checks:
                checks[tag] = [net.loss(e.sample(t,400,96)),net.loss(e.sample(t,500,96,True))]
            return checks[tag]
        modes = ('explore',) if train else MODES
        states = [(e.start,-1,None)]*len(modes)
        steps,codes = [],[]
        for t in range(6):
            codes.append(E.world_code(e.calibration(t)))
            records,actors = [],[]
            for mode,(net,last,saved) in zip(modes,states):
                parent = key(net,t)
                if parent not in cache:
                    cache[parent] = B.build(e,t,net)
                body = cache[parent]
                ancestor,stamp = None,-1
                if saved is not None:
                    snap,stamp = saved
                    ancestor = (snap,[snap.loss(e.sample(t,11,24)),snap.loss(e.sample(t,12,16,True))])
                copies,x,small,valid,widths,prior = B.feature(t,codes,(last,ancestor,stamp),body)
                # A protected snapshot may also be the initial, pre-warmed parent.
                x[:,14] = float(saved is not None)
                if train:
                    pred = np.zeros((2,4,3))
                    probs = np.array([.15,.45,.25,.15])*valid
                    forced = (ids[1]//4)%2==0 and t<3
                    a = (1,1,2)[t] if forced else int(r.choice(4,p=probs/probs.sum()))
                else:
                    pred = np.stack([B.predict(x,m) for m in models])
                    a = choose(mode,t,pred,small,valid,threshold)
                chosen = advance(net,last,saved,copies,a,t)
                assert valid[a] and parent==key(net,t)
                records.append(dict(valid=valid,small=small,width=widths,prior=prior,action=a,
                    pred=pred,mac=body[2],updates=body[3],after=B.fingerprint(chosen[0]),
                    archive=last,previous=stamp,features=x))
                actors.append((chosen,copies))
            for j,(chosen,copies) in enumerate(actors):
                states[j] = chosen
                records[j]['test_loss'] = exam(chosen[0],t)
            steps.append((E.stack(records),actors[0][1],None if train else actors[7][1]))
        # No path below this point can alter any choice. These caches never feed build().
        results = E.stack([step[0] for step in steps])
        truth = np.full((6,4,3,2),np.nan)
        fixed = np.full_like(truth,np.nan)
        weights = np.full((6,4,146),np.nan)
        billed = np.zeros((6,4,2),int)
        digest = np.zeros((6,4,2,32),dtype='u1')
        challenge = np.full((6,4,2),np.nan)
        for t,(_,copies,forced) in enumerate(steps):
            for a,net in enumerate(copies):
                if net is None:
                    continue
                weights[t,a] = B.packed(net)
                current = net
                for j in range(t,min(6,t+3)):
                    h = j-t
                    fixed[t,a,h] = exam(net,j)
                    if h:
                        tag = key(current,j)
                        if tag not in follow:
                            child = deepcopy(current)
                            cost,_ = E.h.work(child,e.sample(j,300,40),0,0)
                            follow[tag] = child,cost
                        current,billed[t,a,h-1] = follow[tag]
                        digest[t,a,h-1] = B.fingerprint(current)
                    truth[t,a,h] = exam(current,j)
            if not train:
                for a,net in enumerate(forced):
                    if net is not None:
                        challenge[t,a] = exam(net,t)
        branches.append(dict(law=e.law,motor=e.motor,code=np.array(codes),truth=truth,fixed=fixed,
                             weights=weights,follow_mac=billed,follow_hash=digest,trial=challenge,**results))
    return dict(seeds=ids,warm=e.warm,start=B.packed(e.start),**E.stack(branches))


def train_model(d):
    x = d['features'][...,0,:,:]
    eligible = d['valid'][...,0,:].copy()
    eligible[...,0] = False
    models = []
    for key in ('truth','fixed'):
        y = B.weighted(d[key])
        delta = y[...,:1,:]-y
        models.append([B.fit(x[eligible],delta[eligible],s) for s in SEEDS])
    small = B.weighted(d['small'][...,0,:,:])
    costs = []
    for price in B.GRID:
        act = np.nanargmin(small+price*(np.arange(4)>0),axis=-1)
        current = np.take_along_axis(y[...,0],act[...,None],axis=-1)[...,0]
        costs.append((current+FEE*(act!=0)).mean())
    return models,float(B.GRID[np.argmin(costs)]),np.array(costs)

def family(diffs):
    tests = {}
    assert len(diffs)==9
    for name,row in diffs.items():
        assert row.shape==(128,)
        if name!='damage':
            assert np.isfinite(row).all()
        groups = [part[np.isfinite(part)] for part in np.split(row,4)]
        series = [float(part.mean()) if len(part) else None for part in groups]
        x = row[np.isfinite(row)]
        n = len(x)
        eligible = n>=24 and all(s is not None for s in series)
        mean = float(x.mean()) if n else None
        low,high,p = None,None,1.
        if n>1:
            se = float(x.std(ddof=1)/np.sqrt(n))
            half = float(student.ppf(.975,n-1))*se
            low,high = mean-half,mean+half
            if eligible:
                p = float(2*student.sf(abs(mean)/se,n-1)) if se else float(mean==0)
        tests[name] = dict(n=n,eligible=eligible,mean=mean,low=low,high=high,p=p,
                           series=series,positive=int((x>0).sum()))
    running = 0.
    for i,r in enumerate(sorted(tests.values(),key=lambda z:z['p'])):
        running = max(running,min(1.,(9-i)*r['p']))
        r.update(holm=running,passed=bool(r['eligible'] and running<=.05 and r['low']>0 and
                                         sum(x>0 for x in r['series'])>=3))
    return tests


def count(x):
    return int(np.count_nonzero(x))


def lines(x):
    return count(x.reshape(len(x),-1).any(1))


def analyze(d):
    y = B.weighted(d['truth'])[:,:,:4].sum(-1)
    target = y[...,:1]-y[...,1:]
    pred = d['pred'][:,:,:4,0,:,1:,:].sum(-1)
    losses = {}
    for key,u in [('full',pred[...,0,:]),('fixed',pred[...,1,:]),('zero',0.)]:
        losses[key] = np.nanmean((target-u)**2,axis=-1).mean((1,2))
    diffs = {'vs_'+k:losses[k]-losses['full'] for k in ('fixed','zero')}
    j = B.mask_loss(d)
    path = j.mean((1,2))
    for k in range(1,7):
        diffs[MODES[k]] = path[:,k]-path[:,0]
    trial = B.weighted(d['trial'])+FEE*(np.arange(4)>0)
    cost = trial[:,:,2,2]-trial[:,:,2,1]
    assert (cost==cost[:,:1]).all()
    harm = cost[:,0]>FEE
    diff = (j[:,:,3:,8]-j[:,:,3:,7]).mean(-1)
    diffs['damage'] = np.where(harm,diff.mean(-1),np.nan)
    tests = family(diffs)
    a = d['action']
    g,p = a[...,0]==2,a[...,0]==3
    challenge = a[:,:,3:,7]
    back = challenge[:,:,0]==3
    sustained = back&~(challenge[:,:,1:]==2).any(-1)
    best = np.nanargmin(trial[:,:,3],axis=-1)==3
    recover = trial[:,:,3,3]<trial[:,:,3,0]
    coverage = dict(growth=lines(g),rollback=lines(p),sustained=lines(sustained[harm]) if harm.any() else 0)
    old = d['test_loss'][...,1].mean((0,1,2))
    safe = bool(old[0]-old[2]<=.002)
    primary = all(tests[k]['passed'] for k in ('vs_fixed','vs_zero','frozen'))
    practical = bool(all(r['passed'] for r in tests.values()) and min(coverage.values())>=12 and safe)
    def outcomes(mask):
        return dict(n=count(mask),access=(challenge[mask]==3).any(-1).sum(0).tolist(),
                    first=back[mask].sum(0).tolist(),sustained=sustained[mask].sum(0).tolist(),
                    later=(challenge[mask,:,1:]==3).any(-1).sum(0).tolist(),
                    beats_keep=recover[mask].sum(0).tolist(),best=best[mask].sum(0).tolist(),
                    hits=(back[mask]&best[mask]).sum(0).tolist(),
                    benefit=diff[mask].mean(0).tolist() if mask.any() else None)
    actual = B.weighted(d['truth'])[...,0]+FEE*(np.arange(4)>0)
    best_free = np.nanargmin(actual,axis=-1)
    return dict(primary=primary,practical=practical,safe=safe,coverage=coverage,
        tests=tests,rmse={k:float(np.sqrt(v.mean())) for k,v in losses.items()},
        J=dict(zip(MODES,path.mean(0).tolist())),old=dict(zip(MODES,old.tolist())),
        counts={m:np.bincount(a[...,k].ravel(),minlength=4).tolist() for k,m in enumerate(MODES)},
        growth=dict(chosen=count(g),beats_F=count(g&(actual[...,2]<actual[...,1])),
                    best=count(g&(best_free==2)),missed=count(~g&(best_free==2))),
        rollback=dict(chosen=count(p),available=count(d['valid'][...,0,3]),
                      beats_K=count(p&(actual[...,3]<actual[...,0])),
                      best=count(p&(best_free==3)),missed=count(~p&(best_free==3))),
        challenge=dict(harm=outcomes(harm),other=outcomes(~harm)),**charge(d))


def main(choice,pre,old,out):
    out.mkdir(exist_ok=False)
    setup(choice,pre,old)
    report = dict(source=B.SOURCE,depth21=B.PREVIOUS,depth22=VERSION,pin=PIN,
                  actions=ACTIONS,modes=MODES,worlds=WORLDS.tolist(),seeds=SEEDS,
                  training_quota=2*810000,other_reserve=600000)
    models,threshold = None,None
    with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(choice,pre,old)) as pool:
        for name,base in PARTS.items():
            blocks = []
            for s in range(base,base+4):
                args = [((s,i),models,threshold) for i in range(32)]
                data = E.stack(list(pool.map(line,args,chunksize=2)))
                np.savez_compressed(out/(str(s)+'.npz'),**data)
                blocks.append(data)
                print(name,s,len(args),'lines',flush=True)
            d = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            if name=='train':
                report['train'] = charge(d)
                models,threshold,costs = train_model(d)
                np.savez_compressed(out/'models.npz',threshold=threshold,costs=costs,grid=B.GRID,
                    **{f'{j}_{i}_{k}':v for j,group in enumerate(models) for i,m in enumerate(group)
                       for k,v in m.items()})
                print('Two targets, three initializations each and threshold frozen',flush=True)
            else:
                report[name] = analyze(d)
    report['passed'] = all(report[name]['practical'] for name in ('test','confirm'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B depth23.py CHOICE_DIR DEPTH21_DIR DEPTH22_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
