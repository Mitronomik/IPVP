"""IPVP B-depth-24. Learned verification choice, protected parent, full follow-up."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

ACTIONS = ('K','F','G','P')
MODES = ('full','first','mean','last','short','nogrow','norollback','K','F','challenge','blocked')
WORLDS = np.array([[0,0,1,0,0,0,0,0],[0,0,1,1,1,1,1,1],[0,0,1,1,1,0,0,0]])
FEE = .00025
SEEDS = (242001,242002,242003)
PARTS = dict(train=243001,test=243101,confirm=243201)
VERSION = '52f782e690c382e9c59d8948451792d390d194a8'
PIN = '2f30651917fc280406aa68a9463ca4a9c6c9933d4c9fb61afc396b83f0b71825'


def setup(choice,pre,old,last):
    global H,B,E
    if sha256((last/'depth23.py').read_bytes()).hexdigest()!=PIN:
        raise ValueError('depth23.py')
    sys.path.insert(0,str(last))
    import depth23 as h
    h.setup(choice,pre,old)
    H,B,E = h,h.B,h.E


def shifted(values,valid,bad,direction=1):
    reports = values.copy()
    reports[bad,valid] = np.roll(reports[bad,valid],direction,axis=0)
    return reports


def inputs(template,report):
    x = template.copy()
    x[:,:2] = report-report[0]
    x[:,6:8] = report[0]
    return x


def history(errors):
    pairs = np.zeros((2,2))
    n = min(len(errors),2)
    if n:
        pairs[:n] = errors[-2:][::-1]
    mask = np.arange(2)<n
    return np.stack([np.r_[pairs.ravel(),mask],np.r_[pairs[:,::-1].ravel(),mask]])


def choose(mode,t,pred,valid):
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
    horizon = min(3,6-t) if mode=='short' else 3
    score = pred[:,:horizon].sum(1)-FEE*(np.arange(4)>0)
    return int(np.where(legal,score,-np.inf).argmax())


def charge(d):
    paid = d['mac'].sum((0,1,2,4))+d['tail_mac'].sum((0,1,2))
    rejected = (d['mac']*(d['action'][...,None]!=np.array([1,2]))).sum((0,1,2,4))
    names = MODES if len(paid)>1 else ('explore',)
    return dict(train_mac=dict(zip(names,paid.tolist())),discarded_mac=dict(zip(names,rejected.tolist())),
                continuation_mac=int(d['follow_mac'].sum()))


def line(args):
    ids,models = args
    train = models is None
    e = E.Env(ids)
    r = e.rng(0,2430)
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
        histories = [[] for _ in modes]
        def probe(net,t,source):
            return [net.loss(e.sample(t,source,24)),net.loss(e.sample(t,source+1,16,True))]
        steps,codes,installed = [],[],[]
        for t in range(6):
            bad = (ids[1]//4)%2 ^ int((ids[1]//8)%2 and t>=3)
            codes.append(E.world_code(e.calibration(t)))
            records,actors = [],[]
            for idx,(mode,(net,last,saved)) in enumerate(zip(modes,states)):
                parent = key(net,t)
                if parent not in cache:
                    cache[parent] = B.build(e,t,net)
                body = cache[parent]
                ancestor,stamp = None,-1
                if saved is not None:
                    snap,stamp = saved
                    ancestor = (snap,probe(snap,t,11))
                copies,x,small,valid,widths,prior = B.feature(t,codes,(last,ancestor,stamp),body)
                x[:,14] = float(saved is not None)
                second = np.array([probe(n,t,13) if n is not None else [np.nan]*2 for n in copies])
                reports = shifted(np.stack([small,second]),valid,bad)
                pair = history(histories[idx])
                if train:
                    gate = np.zeros(2)
                    source = 0
                    pred = np.zeros((4,3))
                    probs = np.array([.15,.45,.25,.15])*valid
                    forced = ids[1]<16 and t<3
                    a = (1,1,2)[t] if forced else int(r.choice(4,p=probs/probs.sum()))
                else:
                    gate = np.mean([B.design(pair,m)@m['head'] for m in models[0]],axis=0)
                    source = int(gate.argmin())
                    if mode=='first':
                        source = 0
                    if mode=='mean':
                        source = 2
                    if mode=='last':
                        source = int(pair[:,0].argmin())
                    report = reports[source] if source!=2 else reports.mean(0)
                    pred = B.predict(inputs(x,report),models[1])
                    a = choose(mode,t,pred,valid)
                if idx==0:
                    mean_pred = np.zeros((4,3)) if train else B.predict(inputs(x,reports.mean(0)),models[1])
                chosen = H.advance(net,last,saved,copies,a,t)
                assert valid[a] and parent==key(net,t)
                feedback = np.array(probe(chosen[0],t,15))
                histories[idx].append(abs(B.weighted(reports[:,a])-B.weighted(feedback)))
                records.append(dict(valid=valid,reports=reports,width=widths,prior=prior,action=a,
                    pred=pred,mac=body[2],updates=body[3],after=B.fingerprint(chosen[0]),
                    archive=last,previous=stamp,context=x[0,8:],history=pair,
                    feedback=feedback,gate=gate,source=source))
                actors.append((chosen,copies))
            states = [state for state,_ in actors]
            installed.append([state[0] for state in states])
            steps.append((E.stack(records),actors[0][1],None if train else actors[9][1],bad,mean_pred))

        # No information from the examiner or continuation cache enters the controller.
        results = E.stack([step[0] for step in steps])
        def learn(current,j):
            tag = key(current,j)
            if tag not in follow:
                child = deepcopy(current)
                cost,_ = E.h.work(child,e.sample(j,300,40),0,0)
                follow[tag] = child,cost
            return follow[tag]
        tail_mac,tail_hash = [],[]
        for j in (6,7):
            children,costs = zip(*(learn(n,j) for n in installed[-1]))
            installed.append(children)
            tail_mac.append(costs)
            tail_hash.append([B.fingerprint(n) for n in children])
        loss = np.array([[exam(n,j) for n in nets] for j,nets in enumerate(installed)])
        truth = np.full((6,4,3,2),np.nan)
        weights = np.full((6,4,146),np.nan)
        billed = np.zeros((6,4,2),int)
        digest = np.zeros((6,4,2,32),dtype='u1')
        challenge = np.full((6,4,2),np.nan)
        for t,(_,copies,forced,_,_) in enumerate(steps):
            for a,net in enumerate(copies):
                if net is None:
                    continue
                weights[t,a] = B.packed(net)
                current = net
                for h in range(3):
                    if h:
                        current,billed[t,a,h-1] = learn(current,t+h)
                        digest[t,a,h-1] = B.fingerprint(current)
                    truth[t,a,h] = exam(current,t+h)
            if not train:
                for a,net in enumerate(forced):
                    if net is not None:
                        challenge[t,a] = exam(net,t)
        branches.append(dict(law=e.law,motor=e.motor,code=np.array(codes),truth=truth,
            weights=weights,follow_mac=billed,follow_hash=digest,trial=challenge,
            bad=np.array([step[3] for step in steps]),mean_pred=np.stack([step[4] for step in steps]),
            test_loss=loss,tail_mac=np.array(tail_mac),tail_hash=np.array(tail_hash),**results))
    return dict(seeds=ids,warm=e.warm,start=B.packed(e.start),**E.stack(branches))


def features(d):
    widths = d['width']
    return np.concatenate([widths[...,None]/9,
        np.broadcast_to(np.eye(4)[:,1:],(*widths.shape,3)),
        np.zeros((*widths.shape,2)),np.broadcast_to(d['context'][...,None,:],(*widths.shape,11))],axis=-1)


def report_error(d):
    y = B.weighted(d['truth'])[...,0]
    return np.nanmean(abs(B.weighted(d['reports'][:,:,:,0])-y[...,None,:]),axis=-1)


def train_model(d):
    x = d['history'].reshape(-1,6)
    y = report_error(d).ravel()
    gates = []
    for seed in SEEDS:
        w = dict(center=x.mean(0),scale=np.maximum(x.std(0),1e-8))
        w['hidden'] = np.random.default_rng(seed).normal(0,1/np.sqrt(6),(6,48))
        f = B.design(x,w)
        w['head'] = np.linalg.solve(f.T@f+2*np.eye(f.shape[1]),f.T@y)
        gates.append(w)
    rows,targets = [],[]
    truth = B.weighted(d['truth'])
    base = features(d)
    for k in np.ndindex(d['bad'].shape):
        key = (*k,0)
        valid = d['valid'][key]
        raw = shifted(d['reports'][key],valid,d['bad'][k],-1)
        eligible = valid & (np.arange(4)>0)
        for report in raw:
            rows.append(inputs(np.c_[np.zeros((4,2)),base[key]],report)[eligible])
            targets.append((truth[k][0]-truth[k])[eligible])
    x,y = np.concatenate(rows),np.concatenate(targets)
    return gates,[B.fit(x,y,s) for s in SEEDS]


def family(diffs):
    tests = {}
    assert len(diffs)==11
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
        running = max(running,min(1.,(11-i)*r['p']))
        r.update(holm=running,passed=bool(r['eligible'] and running<=.05 and r['low']>0 and
                                         sum(x>0 for x in r['series'])>=3))
    return tests


def count(x):
    return int(np.count_nonzero(x))


def lines(x):
    return count(x.reshape(len(x),-1).any(1))


def analyze(d):
    def pick(values,indices):
        return np.take_along_axis(values,indices[...,None],axis=-1)[...,0]
    def average(x):
        return x.mean((1,2))
    a = d['action']
    source = d['source'][...,0]
    err = report_error(d)
    picked = pick(err,source)
    q = B.weighted(d['truth']).sum(-1)+FEE*(np.arange(4)>0)
    mean_score = d['mean_pred'].sum(-1)-FEE*(np.arange(4)>0)
    alt = np.nanargmax(mean_score,axis=-1)
    regret = pick(q,a[...,0])-np.nanmin(q,axis=-1)
    other = pick(q,alt)-np.nanmin(q,axis=-1)
    diffs = {'signal':average(err.mean(-1)-picked),'regret':average(other-regret)}
    acts = np.concatenate([a,np.ones_like(a[:,:,:2])],axis=2)
    j = B.weighted(d['test_loss'])+FEE*(acts!=0)
    path = average(j)
    for k in range(1,9):
        diffs[MODES[k]] = path[:,k]-path[:,0]
    trial = B.weighted(d['trial'])+FEE*(np.arange(4)>0)
    cost = trial[:,:,2,2]-trial[:,:,2,1]
    assert (cost==cost[:,:1]).all()
    harm = cost[:,0]>FEE
    diff = (j[:,:,3:,10]-j[:,:,3:,9]).mean(-1)
    diffs['damage'] = np.where(harm,diff.mean(-1),np.nan)
    tests = family(diffs)
    g,p = a[...,0]==2,a[...,0]==3
    challenge = a[:,:,3:,9]
    back = challenge[:,:,0]==3
    sustained = back&~(challenge[:,:,1:]==2).any(-1)
    best = np.nanargmin(trial[:,:,3],axis=-1)==3
    recover = trial[:,:,3,3]<trial[:,:,3,0]
    coverage = dict(growth=lines(g),rollback=lines(p),sustained=lines(sustained[harm]) if harm.any() else 0)
    old = d['test_loss'][...,1].mean((0,1,2))
    safe = bool(old[0]-old[5]<=.002)
    primary = all(tests[k]['passed'] for k in ('signal','regret','mean'))
    practical = bool(all(r['passed'] for r in tests.values()) and min(coverage.values())>=12 and safe)
    def outcomes(mask):
        return dict(n=count(mask),access=(challenge[mask]==3).any(-1).sum(0).tolist(),
                    first=back[mask].sum(0).tolist(),sustained=sustained[mask].sum(0).tolist(),
                    later=(challenge[mask,:,1:]==3).any(-1).sum(0).tolist(),
                    beats_keep=recover[mask].sum(0).tolist(),best=best[mask].sum(0).tolist(),
                    hits=(back[mask]&best[mask]).sum(0).tolist(),
                    benefit=diff[mask].mean(0).tolist() if mask.any() else None)
    best_free = np.nanargmin(q,axis=-1)
    switch = d['bad'][:,0,0]!=d['bad'][:,0,3]
    clean = source!=d['bad']
    def regime(rows):
        return dict(n=count(rows),clean_by_step=clean[rows].mean((0,1)).tolist(),
                    J=dict(zip(MODES,path[rows].mean(0).tolist())))
    return dict(primary=primary,practical=practical,safe=safe,coverage=coverage,tests=tests,
        error=dict(full=float(picked.mean()),random=float(err.mean())),
        regret=dict(full=float(regret.mean()),mean=float(other.mean()),disagree=count(alt!=a[...,0])),
        stable=regime(~switch),switch=regime(switch),
        J=dict(zip(MODES,path.mean(0).tolist())),old=dict(zip(MODES,old.tolist())),
        counts={m:np.bincount(a[...,k].ravel(),minlength=4).tolist() for k,m in enumerate(MODES)},
        growth=dict(chosen=count(g),beats_F=count(g&(q[...,2]<q[...,1])),
                    best=count(g&(best_free==2)),missed=count(~g&(best_free==2)),
                    full_by_step=g.sum((0,1)).tolist(),short_by_step=(a[...,4]==2).sum((0,1)).tolist()),
        rollback=dict(chosen=count(p),available=count(d['valid'][...,0,3]),
                      beats_K=count(p&(q[...,3]<q[...,0])),
                      best=count(p&(best_free==3)),missed=count(~p&(best_free==3))),
        challenge=dict(harm=outcomes(harm),other=outcomes(~harm)),**charge(d))


def main(choice,pre,old,last,out):
    out.mkdir(exist_ok=False)
    setup(choice,pre,old,last)
    report = dict(source=B.SOURCE,depth21=B.PREVIOUS,depth22=H.VERSION,depth23=VERSION,pin=PIN,
                  actions=ACTIONS,modes=MODES,worlds=WORLDS.tolist(),seeds=SEEDS,
                  training_quota=2*810000,other_reserve=1200000)
    models = None
    with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=(choice,pre,old,last)) as pool:
        for name,base in PARTS.items():
            blocks = []
            for s in range(base,base+4):
                args = [((s,i),models) for i in range(32)]
                data = E.stack(list(pool.map(line,args,chunksize=2)))
                np.savez_compressed(out/(str(s)+'.npz'),**data)
                blocks.append(data)
                print(name,s,len(args),'lines',flush=True)
            d = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            if name=='train':
                report['train'] = charge(d)
                models = train_model(d)
                np.savez_compressed(out/'models.npz',
                    **{f'{j}_{i}_{k}':v for j,group in enumerate(models) for i,m in enumerate(group)
                       for k,v in m.items()})
                print('Source and action predictors, three initializations each, frozen',flush=True)
            else:
                report[name] = analyze(d)
    report['passed'] = all(report[name]['practical'] for name in ('test','confirm'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=6 or not __debug__:
        raise SystemExit('python3 -B depth24.py CHOICE_DIR DEPTH21_DIR DEPTH22_DIR DEPTH23_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
