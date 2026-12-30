"""B-depth-26. Learn when to buy a paired G/F measurement instead of the usual second probes."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

ACTIONS = ('K','F','G','P')
MODES = ('full','old','F','always','alternate','threshold')
ROUTES = ('F','K','R','V','C')
WORLDS = ('stable0','stable1','swap0','swap1')
SEEDS = (263501,263502,263503)
PARTS = dict(train=263001,test=263101,confirm=263201)
GRID = np.array([-1e6,-.04,-.02,-.01,-.005,-.0025,0,.0025,.005,.01,.02,.04,.08,.16,1e6])
FEE = .00025
VERSION = '321d52c2ee59f79cbdd6f50f5bf99a60c5d5426e'
PIN = {'depth25.py':'212606c7b2e833612d9ed80c4c70fa49fabc5b89b6b066c523712e5cd7ac86d9',
       'results/models.npz':'4a1ef42c3a2289b5453bb8221cb1974d2bf1dbcb0d0f704ecc6d3a9d0679d21e'}


def setup(choice,pre,old,last,current,previous):
    global D,C,H,B,E,TRUST,ACT,BASE
    for name,pin in PIN.items():
        if sha256((previous/name).read_bytes()).hexdigest()!=pin:
            raise ValueError(name)
    sys.path.insert(0,str(previous))
    import depth25 as d
    d.setup(choice,pre,old,last,current)
    D,C,H,B,E,TRUST,ACT = d,d.C,d.H,d.B,d.E,d.TRUST,d.ACT
    with np.load(previous/'results/models.npz',allow_pickle=False) as w:
        BASE = [{k[7:]:w[k] for k in w if k.startswith(f'gate_{i}_')} for i in range(3)]


def symmetric(rows):
    return np.r_[rows.mean(0),abs(rows[0]-rows[1])]


def suggestions(width,ctx,first,lag,hist,flip):
    slots = [1,0] if flip else [0,1]
    votes,rows = [],[]
    for idx in slots:
        report = first[idx]
        x = np.concatenate([report-report[0],width[:,None]/9,np.eye(4)[:,1:],
                            np.broadcast_to(np.r_[report[0],ctx],(4,13))],axis=1)
        scores = B.predict(x,ACT).sum(1)-FEE*(np.arange(4)>0)
        vote = np.nanargmax(scores)
        votes.append(vote)
        rows.append(np.r_[np.eye(4)[vote],scores[1:],report.ravel(),lag[idx],hist[idx,0],hist[idx,2]])
    return np.array(votes),np.r_[width/9,ctx[4:],hist[0,4:],symmetric(np.nan_to_num(rows))]


def pair_choice(readout,flip):
    # The input slots carry externally shuffled candidates. Tie goes to the baseline.
    f,g = readout[::-1] if flip else readout
    return 2 if .8*g[0]+.2*g[1]<.8*f[0]+.2*f[1] and g[1]-f[1]<=.002 else 1


def query(mode,t,pred,gap,threshold):
    if mode=='threshold':
        return gap>threshold
    if mode=='alternate':
        return t%2==0
    if mode=='full':
        return pred>0
    return mode=='always'


def line(args):
    ids,models,threshold = args
    train = models is None
    e = E.Env(ids)
    r = e.rng(0,2630)
    law = int(r.integers(2))
    motor = int(r.integers(4))
    turns = np.array([motor,(motor+int(r.integers(1,4)))%4])
    world = C.WORLDS[int(r.integers(3))]
    e.law = world^law
    e.motor = turns[world]
    e.sample.cache_clear()
    direction = int(r.choice([-1,1])) if train else (1 if ids[0]<263200 else -1)
    regimes = [int(r.integers(4))] if train else range(4)
    flips = e.rng(0,2631).integers(2,size=(6,2))
    cache,checks,follow,branches = {},{},{},[]
    observations = {}
    def key(net,t):
        return t,B.fingerprint(net).tobytes()
    def probe(net,t,source,factor):
        tag = (*key(net,t),source,factor)
        if tag not in observations:
            observations[tag] = np.array([net.loss(e.sample(t,source,12*factor)),
                                          net.loss(e.sample(t,source+1,8*factor,True))])
        return observations[tag]
    def readings(nets,t,source,bad):
        valid = np.array([n is not None for n in nets])
        raw = np.array([[probe(n,t,k,1) if n is not None else [np.nan]*2 for n in nets]
                        for k in (source,source+2)])
        return C.shifted(raw,valid,bad,direction)
    def compare(copies,t,m):
        ix = (2,1) if flips[t,1] else (1,2)
        return np.stack([probe(copies[j],t,29,m) for j in ix])
    def exam(net,t):
        tag = key(net,t)
        if tag not in checks:
            checks[tag] = [net.loss(e.sample(t,400,96)),net.loss(e.sample(t,500,96,True))]
        return checks[tag]
    for regime in regimes:
        modes = ('explore',) if train else MODES
        states = [(e.start,-1,None)]*len(modes)
        histories = [[] for _ in modes]
        steps,codes,installed = [],[],[]
        for t in range(6):
            bad = 1-(regime%2 ^ int(regime>=2 and t>=3))
            codes.append(E.world_code(e.calibration(t)))
            records,actors = [],[]
            for idx,(mode,(net,last,saved)) in enumerate(zip(modes,states)):
                parent = key(net,t)
                if parent not in cache:
                    cache[parent] = D.build(e,t,net)
                body,mac,updates = cache[parent]
                copies = list(body)
                stamp = -1
                if saved is not None:
                    copies[3],stamp = saved
                width = np.array([n.n if n is not None else 0 for n in copies])
                valid = width>0
                m = int(valid.sum())
                ctx = D.context(codes,last,stamp,width)
                first = readings(copies,t,17,bad)
                pair = C.history(histories[idx])
                lag = np.mean([B.design(pair,w)@w['head'] for w in TRUST],axis=0)
                base_x = D.gate_inputs(width,first,pair,lag)
                old_scores = np.mean([B.design(base_x,w)@w['head'] for w in BASE],axis=0)
                default = D.route('full',old_scores,0.,0.)
                votes,x = suggestions(width,ctx,first,lag,pair,flips[t,0])
                gap = (B.weighted(first[:,1])-B.weighted(first[:,2])).max()
                pred = 0. if train else float(np.mean([B.design(x,w)@w['head'] for w in models]))
                # No extra readings have been requested at this point.
                ask = valid[2] and (r.random()<.5 if train else query(mode,t,pred,gap,threshold))
                plan = 4 if ask else (0 if mode=='F' else default)
                repeat = readings(copies,t,21,bad) if plan<3 else np.full_like(first,np.nan)
                check = probe(net,t,25,2*m) if plan==3 else np.full(2,np.nan)
                duel = compare(copies,t,m) if plan==4 else np.full((2,2),np.nan)
                if ask:
                    a,source = pair_choice(duel,flips[t,1]),-1
                else:
                    a,source = D.advice(plan,width,ctx,first,lag,repeat,check)
                chosen = H.advance(net,last,saved,copies,a,t)
                assert valid[a] and parent==key(net,t)
                feedback = probe(chosen[0],t,27,2)
                histories[idx].append(abs(B.weighted(first[:,a])-B.weighted(feedback)))
                records.append(dict(valid=valid,width=width,action=a,plan=plan,source=source,
                    pred=pred,mac=mac,updates=updates,after=B.fingerprint(chosen[0]),
                    archive=last,previous=stamp,context=ctx,history=pair,feedback=feedback,
                    lag=lag,first=first,repeat=repeat,check=check,probes=80*m+40,
                    votes=votes,duel=duel,default=default))
                actors.append((chosen,copies))
            states = [state for state,_ in actors]
            installed.append([state[0] for state in states])
            steps.append((E.stack(records),actors[0][1],bad))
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
        alternative = []
        for t,(rows,copies,bad) in enumerate(steps):
            # Shadow readings are for training and same-parent evaluation only.
            again = readings(copies,t,21,bad)
            ref = probe(copies[0],t,25,2*int(rows['valid'][0].sum()))
            inputs = [rows[k][0] for k in ('width','context','first','lag')]
            default = rows['default'][0]
            options,source = zip(*(D.advice(p,*inputs,again,ref) for p in (default,3,2)))
            m = int(rows['valid'][0].sum())
            duel = compare(copies,t,m) if copies[2] is not None else np.full((2,2),np.nan)
            direct = pair_choice(duel,flips[t,1]) if copies[2] is not None else -1
            alternative.append(dict(cf_repeat=again,cf_check=ref,cf_duel=duel,direct=direct,
                                    options=options,cf_source=source))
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
        branches.append(dict(regime=regime,law=e.law,motor=e.motor,code=np.array(codes),truth=truth,
            weights=weights,follow_mac=billed,follow_hash=digest,bad=np.array([step[2] for step in steps]),
            test_loss=loss,tail_mac=np.array(tail_mac),tail_hash=np.array(tail_hash),
            **results,**E.stack(alternative)))
    return dict(seeds=ids,warm=e.warm,start=B.packed(e.start),direction=direction,flips=flips,**E.stack(branches))


def local(d):
    return B.weighted(d['truth']).sum(-1)+FEE*(np.arange(4)>0)


def take(q,a):
    return np.take_along_axis(q,a[...,None],axis=-1)[...,0]


def train_model(d):
    rows = []
    valid = d['valid'][...,0,2]
    for i,b,t in np.argwhere(valid):
        key = i,b,t,0
        data = [d[k][key] for k in ('width','context','first','lag','history')]
        _,x = suggestions(*data,d['flips'][i,t,0])
        rows.append(x)
    x = np.stack(rows)
    q = local(d)[valid]
    base = take(q,d['options'][...,0][valid])
    checked = take(q,d['direct'][valid])
    y = base-checked
    first = d['first'][...,0,:,:,:][valid]
    gap = (B.weighted(first[:,:,1])-B.weighted(first[:,:,2])).max(-1)
    costs = np.array([np.where(gap>c,checked,base).mean() for c in GRID])
    models = []
    for seed in SEEDS:
        w = dict(center=x.mean(0),scale=np.maximum(x.std(0),1e-8))
        w['hidden'] = np.random.default_rng(seed).normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],48))
        phi = B.design(x,w)
        w['head'] = np.linalg.solve(phi.T@phi+2*np.eye(phi.shape[1]),phi.T@y)
        models.append(w)
    return models,float(GRID[costs.argmin()]),costs


def family(diffs):
    tests = {}
    assert len(diffs)==10
    for name,row in diffs.items():
        assert row.shape==(128,)
        if name!='selectivity':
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
        running = max(running,min(1.,(10-i)*r['p']))
        r.update(holm=running,passed=bool(r['eligible'] and running<=.05 and r['low']>0 and
                                         sum(x>0 for x in r['series'])>=3))
    return tests


def count(x):
    return int(np.count_nonzero(x))


def lines(x):
    return count(x.reshape(len(x),-1).any(1))


def charge(d):
    paid = d['mac'].sum((0,1,2,4))+d['tail_mac'].sum((0,1,2))
    rejected = (d['mac']*(d['action'][...,None]!=np.array([1,2]))).sum((0,1,2,4))
    probes = d['probes'].sum((0,1,2))
    names = MODES if len(paid)>1 else ('explore',)
    return dict(train_mac=dict(zip(names,paid.tolist())),discarded_mac=dict(zip(names,rejected.tolist())),
                probes=dict(zip(names,probes.tolist())),continuation_mac=int(d['follow_mac'].sum()))


def analyze(d):
    a = d['action']
    acts = np.concatenate([a,np.ones_like(a[:,:,:2])],axis=2)
    j = B.weighted(d['test_loss'])+FEE*(acts!=0)
    path = j.mean((1,2))
    q = local(d)
    current = a[...,0]
    ask = d['plan'][...,0]==4
    allowed = d['valid'][...,0,2]
    silent = allowed&~(d['votes'][...,0,:]==2).any(-1)
    omitted = allowed&~(d['options'][...,1:]==2).any(-1)
    base = d['options'][...,0]
    assert np.array_equal(np.where(ask,d['direct'],base),current)
    value = take(q,current)
    regret = value-np.nanmin(q,axis=-1)
    improvement = take(q,base)-value
    optimum = np.nanargmin(q,axis=-1)==2
    def rate(mask):
        num = (mask&ask).sum((1,2))
        den = mask.sum((1,2))
        return np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)
    diffs = {k:path[:,i]-path[:,0] for i,k in enumerate(MODES) if i}
    diffs['silent'] = np.where(silent,improvement,0.).mean((1,2))
    diffs['selectivity'] = rate(silent&optimum)-rate(silent&~optimum)
    for b in range(2):
        diffs[WORLDS[b]] = .002+j[:,b,:,2].mean(1)-j[:,b,:,0].mean(1)
    old = d['test_loss'][...,1].mean((1,2))
    diffs['retention'] = .002+old[:,2]-old[:,0]
    tests = family(diffs)
    primary = all(tests[k]['passed'] for k in ('old','F','silent','selectivity'))
    practical = all(r['passed'] for r in tests.values())
    def details(mask):
        growth = current==2
        missed = mask&optimum&~growth
        harm = mask&growth&(value>q[...,1])
        return dict(n=count(mask),lines=lines(mask),requests=count(mask&ask),optimal=count(mask&optimum),
            asked_when_optimal=count(mask&optimum&ask),growth=count(mask&growth),hits=count(mask&optimum&growth),
            missed=count(missed),lost=float(regret[missed].sum()),harm=count(harm),
            damage=float((value-q[...,1])[harm].sum()),saved=float(improvement[mask].sum()))
    return dict(primary=primary,practical=practical,tests=tests,
        J=dict(zip(MODES,path.mean(0).tolist())),old_loss=dict(zip(MODES,old.mean(0).tolist())),
        world_J={w:dict(zip(MODES,j[:,b].mean((0,1)).tolist())) for b,w in enumerate(WORLDS)},
        counts={m:np.bincount(a[...,k].ravel(),minlength=4).tolist() for k,m in enumerate(MODES)},
        routes={m:np.bincount(d['plan'][...,k].ravel(),minlength=5).tolist() for k,m in enumerate(MODES)},
        pair_probes={m:int((40*d['valid'][...,k,:].sum(-1)*(d['plan'][...,k]==4)).sum())
                     for k,m in enumerate(MODES)},
        available=details(allowed),silent=details(silent),omitted=details(omitted),
        regret=dict(full=float(regret.mean()),old=float((take(q,base)-np.nanmin(q,axis=-1)).mean()),
                    changed=count(current!=base)),**charge(d))


def main(choice,pre,old,last,current,previous,out):
    out.mkdir(exist_ok=False)
    args = choice,pre,old,last,current,previous
    setup(*args)
    report = dict(source=B.SOURCE,depth21=B.PREVIOUS,depth22=H.VERSION,depth23=C.VERSION,
                  depth24=D.VERSION,depth25=VERSION,pin=PIN,actions=ACTIONS,modes=MODES,routes=ROUTES,
                  worlds=WORLDS,seeds=SEEDS,training_quota=2*810000,probe_cap=360,controller_mac=200000)
    models,threshold = None,None
    with ProcessPoolExecutor(max_workers=3,initializer=setup,initargs=args) as pool:
        for name,base in PARTS.items():
            blocks = []
            for s in range(base,base+4):
                items = [((s,i),models,threshold) for i in range(32)]
                data = E.stack(list(pool.map(line,items,chunksize=2)))
                np.savez_compressed(out/(str(s)+'.npz'),**data)
                blocks.append(data)
                print(name,s,len(items),'lines',flush=True)
            d = {k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
            if name=='train':
                report['train'] = charge(d)
                models,threshold,costs = train_model(d)
                np.savez_compressed(out/'models.npz',threshold=threshold,grid=GRID,costs=costs,
                    **{f'gate_{i}_{k}':v for i,m in enumerate(models) for k,v in m.items()},
                    **{f'base_{j}_{i}_{k}':v for j,group in enumerate([TRUST,ACT,BASE])
                       for i,m in enumerate(group) for k,v in m.items()})
                print('Three request models and threshold frozen',flush=True)
            else:
                report[name] = analyze(d)
    report['passed'] = all(report[name]['practical'] for name in ('test','confirm'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=8 or not __debug__:
        raise SystemExit('python3 -B depth26.py CHOICE_DIR DEPTH21_DIR DEPTH22_DIR DEPTH23_DIR DEPTH24_DIR DEPTH25_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
