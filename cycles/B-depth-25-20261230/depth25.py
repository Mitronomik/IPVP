"""B-depth-25. Select a current-parent check before replacing D0 under one probe budget."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import t as student

ACTIONS = ('K','F','G','P')
MODES = ('full','without','repeat','alwaysV','threshold','mean','F')
ROUTES = ('F','K','R','V','mean')
WORLDS = ('stable0','stable1','swap0','swap1')
SEEDS = (253501,253502,253503)
PARTS = dict(train=253001,test=253101,confirm=253201)
GRID = np.array([-1.,0,.001,.0025,.005,.01,.02,.04,.08,.16,1e6])
FEE = .00025
VERSION = '193c03da06b9c9650c5d75cd0b876f739f6eb916'
PIN = {'depth24.py':'99dbd97cdee0745dca51217c700f083647b2fbd2604140ada4e9c27c2a4803e5',
       'results/models.npz':'dbe9f574a2679da5c2561e260165e859ac70e9134055a54987d7fe7d96963719'}


def setup(choice,pre,old,last,current):
    global C,H,B,E,TRUST,ACT
    for name,pin in PIN.items():
        if sha256((current/name).read_bytes()).hexdigest()!=pin:
            raise ValueError(name)
    sys.path.insert(0,str(current))
    import depth24 as c
    c.setup(choice,pre,old,last)
    C,H,B,E = c,c.H,c.B,c.E
    with np.load(current/'results/models.npz',allow_pickle=False) as w:
        TRUST,ACT = [[{k[4:]:w[k] for k in w if k.startswith(f'{j}_{i}_')}
                      for i in range(3)] for j in range(2)]
    for model in ACT[1:]:
        np.testing.assert_array_equal(model['center'][8:12],ACT[0]['center'][8:12])


def build(e,t,model):
    # No graph observer or true K error enters the gate.
    trials = [model,deepcopy(model),None,None]
    packet = e.sample(t,300,40)
    if model.n<9:
        trials[2] = model.grow(3,e.rng(t,30),cap=9)
        np.testing.assert_allclose(model.forward(packet[0])[0],trials[2].forward(packet[0])[0],
                                   atol=1e-12,rtol=0.)
    mac = np.zeros(2,dtype=int)
    steps = np.zeros(2,dtype=int)
    for i,net in enumerate(trials[1:3]):
        if net is not None:
            mac[i],steps[i] = E.h.work(net,packet,0,0)
    return trials,mac,steps


def context(codes,last,stamp,width):
    now = codes[-1]
    old = codes[last] if last>=0 else np.zeros(12)
    return np.r_[ACT[0]['center'][8:12],width[0]/9,float(last>=0),float(width[3]>0),
                 np.linalg.norm(old-now),np.linalg.norm(codes[stamp]-now) if stamp>=0 else 0.,
                 np.linalg.norm(now),np.linalg.norm(now[:4])]


def recommend(width,ctx,report):
    x = np.concatenate([report-report[0],width[:,None]/9,np.eye(4)[:,1:],
        np.broadcast_to(np.r_[report[0],ctx],(4,13))],axis=1)
    pred = B.predict(x,ACT)
    return C.choose('full',0,pred,width>0)


def gate_inputs(width,first,hist,lag):
    # Put the previously favoured source first, without revealing its true identity.
    order = np.argsort(lag,kind='stable')
    ratings = np.nan_to_num(B.weighted(first)[order])
    return np.r_[width/9,ratings.ravel(),abs(ratings[0]-ratings[1]),lag[order],hist[order[0]]]


def route(mode,pred,gap,threshold):
    if mode=='threshold':
        return 3 if gap>threshold else 0
    if mode in ('full','without'):
        scores = np.r_[0.,pred[::-1]]
        return int(scores[:3 if mode=='without' else 4].argmax())
    return {'repeat':2,'alwaysV':3,'mean':4,'F':0}[mode]


def advice(m,width,ctx,first,lag,repeat,check):
    if m<2:
        return 1-m,-1
    if m==3:
        source = int(abs(B.weighted(first[:,0])-B.weighted(check)).argmin())
        report = first[source]
    else:
        source = 2 if m==4 else int(lag.argmin())
        report = (first+repeat)/2
        report = report.mean(0) if source==2 else report[source]
    return recommend(width,ctx,report),source


def line(args):
    ids,models,threshold = args
    train = models is None
    e = E.Env(ids)
    r = e.rng(0,2530)
    law = int(r.integers(2))
    motor = int(r.integers(4))
    turns = np.array([motor,(motor+int(r.integers(1,4)))%4])
    world = C.WORLDS[int(r.integers(3))]
    e.law = world^law
    e.motor = turns[world]
    e.sample.cache_clear()
    direction = int(r.choice([-1,1])) if train else (1 if ids[0]<253200 else -1)
    regimes = [int(r.integers(4))] if train else range(4)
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
                    cache[parent] = build(e,t,net)
                body,mac,updates = cache[parent]
                copies = list(body)
                stamp = -1
                if saved is not None:
                    copies[3],stamp = saved
                width = np.array([n.n if n is not None else 0 for n in copies])
                valid = width>0
                m = int(valid.sum())
                ctx = context(codes,last,stamp,width)
                first = readings(copies,t,17,bad)
                pair = C.history(histories[idx])
                lag = np.mean([B.design(pair,w)@w['head'] for w in TRUST],axis=0)
                x = gate_inputs(width,first,pair,lag)
                gap = abs(np.diff(B.weighted(first[:,0]))[0])
                # Route is fixed before requesting either second observation.
                pred = np.zeros(3) if train else np.mean([B.design(x,w)@w['head'] for w in models],axis=0)
                plan = -1 if train else route(mode,pred,gap,threshold)
                repeat = np.full_like(first,np.nan) if plan==3 else readings(copies,t,21,bad)
                check = probe(net,t,25,2*m) if plan==3 else np.full(2,np.nan)
                if train:
                    probs = np.array([.15,.45,.25,.15])*valid
                    forced = ids[1]<16 and t<3
                    a = (1,1,2)[t] if forced else int(r.choice(4,p=probs/probs.sum()))
                    source = -1
                else:
                    a,source = advice(plan,width,ctx,first,lag,repeat,check)
                chosen = H.advance(net,last,saved,copies,a,t)
                assert valid[a] and parent==key(net,t)
                feedback = probe(chosen[0],t,27,2)
                histories[idx].append(abs(B.weighted(first[:,a])-B.weighted(feedback)))
                records.append(dict(valid=valid,width=width,action=a,plan=plan,source=source,
                    pred=pred,mac=mac,updates=updates,after=B.fingerprint(chosen[0]),
                    archive=last,previous=stamp,context=ctx,history=pair,feedback=feedback,
                    lag=lag,first=first,repeat=repeat,check=check,probes=80*m+40))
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
            options,source = zip(*(advice(p,*inputs,again,ref) for p in (3,2,1)))
            alternative.append(dict(cf_repeat=again,cf_check=ref,options=options,cf_source=source))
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
    return dict(seeds=ids,warm=e.warm,start=B.packed(e.start),direction=direction,**E.stack(branches))


def local(d):
    return B.weighted(d['truth']).sum(-1)+FEE*(np.arange(4)>0)


def train_model(d):
    x = np.stack([gate_inputs(*[d[k][(*pos,0)] for k in ('width','first','history','lag')])
                  for pos in np.ndindex(d['bad'].shape)])
    q = local(d)
    selected = np.take_along_axis(q,d['options'],axis=-1)
    y = (q[...,1:2]-selected).reshape(-1,3)
    gap = abs(np.diff(B.weighted(d['first'][...,0,:,0,:]),axis=-1)[...,0])
    costs = np.array([np.where(gap>c,selected[...,0],q[...,1]).mean() for c in GRID])
    return [B.fit(x,y,s) for s in SEEDS],float(GRID[costs.argmin()]),costs


def family(diffs):
    tests = {}
    assert len(diffs)==9
    for name,row in diffs.items():
        assert row.shape==(128,)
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
    v = d['plan'][...,0]
    score = np.concatenate([np.zeros((*v.shape,1)),d['pred'][...,0,::-1]],axis=-1)
    available = np.concatenate([np.ones((*v.shape,1),int),d['options'][...,::-1]],axis=-1)
    def pick(values,indices):
        return np.take_along_axis(values,indices[...,None],axis=-1)[...,0]
    assert np.array_equal(pick(available,score.argmax(-1)),current)
    other = pick(available,score[...,:3].argmax(-1))
    value = pick(q,current)
    regret = value-np.nanmin(q,axis=-1)
    gap = pick(q,other)-np.nanmin(q,axis=-1)
    diffs = {'local':(gap-regret).mean((1,2))}
    for k in range(1,len(MODES)):
        diffs[MODES[k]] = path[:,k]-path[:,0]
    for b in range(2):
        diffs[WORLDS[b]] = .002+j[:,b,:,6].mean(1)-j[:,b,:,0].mean(1)
    tests = family(diffs)
    coverage = dict(verify=lines(v==3),direct=lines(v<2))
    primary = all(tests[k]['passed'] for k in ('local','without','repeat'))
    practical = bool(all(r['passed'] for r in tests.values()) and min(coverage.values())>=12)
    def event(mask,loss):
        return dict(n=count(mask),lines=lines(mask),total=float(loss[mask].sum()))
    misses = (current!=2)&(np.nanargmin(q,axis=-1)==2)
    harm = (current>=2)&(value>q[...,1])
    delay = (current==0)&(value>q[...,1])
    direct = (v<2)&(regret>0)
    src = d['source'][...,0]
    bad = src==d['bad']
    return dict(primary=primary,practical=practical,tests=tests,coverage=coverage,
        J=dict(zip(MODES,path.mean(0).tolist())),world_J={w:dict(zip(MODES,j[:,b].mean((0,1)).tolist()))
                                                          for b,w in enumerate(WORLDS)},
        counts={m:np.bincount(a[...,k].ravel(),minlength=4).tolist() for k,m in enumerate(MODES)},
        routes={m:np.bincount(d['plan'][...,k].ravel(),minlength=5).tolist() for k,m in enumerate(MODES)},
        regret=dict(full=float(regret.mean()),without=float(gap.mean()),changed=count(current!=other)),
        missed=event(misses,value-q[...,2]),harm=event(harm,value-q[...,1]),
        delay=event(delay,value-q[...,1]),direct=event(direct,regret),
        mismatches=dict(V=count(bad&(v==3)),R=count(bad&(v==2))),**charge(d))


def main(choice,pre,old,last,current,out):
    out.mkdir(exist_ok=False)
    args = choice,pre,old,last,current
    setup(*args)
    report = dict(source=B.SOURCE,depth21=B.PREVIOUS,depth22=H.VERSION,depth23=C.VERSION,
                  depth24=VERSION,pin=PIN,actions=ACTIONS,modes=MODES,routes=ROUTES,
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
                    **{f'base_{j}_{i}_{k}':v for j,group in enumerate([TRUST,ACT])
                       for i,m in enumerate(group) for k,v in m.items()})
                print('Three gate models and threshold frozen',flush=True)
            else:
                report[name] = analyze(d)
    report['passed'] = all(report[name]['practical'] for name in ('test','confirm'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=7 or not __debug__:
        raise SystemExit('python3 -B depth25.py CHOICE_DIR DEPTH21_DIR DEPTH22_DIR DEPTH23_DIR DEPTH24_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
