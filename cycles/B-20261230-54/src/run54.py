"""Historical replay only. The external test module is not a dependency."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib,sys,csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B53 = ROOT.parent/'B-20261230-53'
sys.path.insert(0,str(B53/'src'))
from run53 import prior,logs,read,save,same,digest,a,TRAIN,VALID,KNOWN,learn
from matched53 import match
import criterion54 as c

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
PRICES = np.array([.008,.016,.032])
N = 1024


def make_summary(data):
    tasks,idx,hits = data[:3]
    tabs = {m:(freq,w,factor) for m,freq,w,factor in match(tasks,idx,hits)}

    @lru_cache(None)
    def delayed(m,d):
        factor = tabs[m][2]
        return (factor*(tasks.change(d) @ a.kernel(m,d).T)).sum(1)

    @lru_cache(None)
    def summary(m,d,v,r):
        freq,w,_ = tabs[m]
        e = (freq*tasks.value(m,d,v,r)).sum(1)
        y = delayed(m,d)
        x = np.array([w@((e-y)**2),w@e,w@y,w@(e*e),w@(y*y),w@(e*y)])
        return x,e

    def feedback(m,d,v,r):
        w = tabs[m][1]
        e = summary(m,d,v,r)[1]
        return [w@(((e[:,None]>PRICES)*(delayed(m,z)[:,None]-PRICES)).mean(1))
                for z in (m,1)]
    return summary,feedback


def examples(seed,summary,feedback):
    rng = np.random.default_rng([seed,540])
    routes = []
    for m in a.PREFIX:
        for i in range(N):
            d,v = map(int,rng.integers(1,m+1,2))
            r = int(rng.integers(max(0,d+v-m),min(d,v)+1))
            routes.append((m,d,v,r))
    x = np.stack([summary(*z)[0] for z in routes])
    y = np.array([feedback(*z) for z in routes])
    perm = np.concatenate([rng.permutation(N)+i*N for i in range(2)])
    return np.array(routes),x,np.column_stack((y,y[perm,0]))


def keys(t):
    return list(zip(t.n,t.k,t.old,t.new))


def admission(train,valid,summary):
    # Prices and prefixes within an episode share the same paid observations.
    tr = {key:i for i,key in enumerate(keys(train[0]))}
    t,idx,hits,_,ep = valid
    link = np.array([tr.get(k,-1) for k in keys(t)])[idx]
    signals = {}
    for i,m in enumerate(a.PREFIX):
        j = hits[:,i]
        tail = (hits[:,2]-j)/(32-m)
        unit = learn.H*(t.g[0]+tail*(t.g[1]-t.g[0]))
        signals[m,False] = t.change(m)[idx,j]*unit
        signals[m,True] = (t.change(1)[idx,0]*(1-j/m)+t.change(1)[idx,1]*(j/m))*unit

    def payout(m,route,short):
        estimates = np.r_[summary(m,*route)[1],0.]
        e = estimates[link]
        cash = signals[m,short]
        amount = sum((e>p)*(cash-p) for p in PRICES)/len(PRICES)
        return np.bincount(ep,weights=amount,minlength=VALID*len(KNOWN))

    def episodes(theta,short):
        return np.mean([payout(m,r,short) for m,r in zip(a.PREFIX,c.shapes(theta))],axis=0)
    return payout,episodes,int((link<0).sum())


def package(seed):
    nets,g,actions,prev,base = prior(seed)
    path = B53/f'A/artifacts/roles_{seed}.zip'
    h,d = read(path)
    assert h['base']==base and h['target']=='matched_action'
    data = []
    for part,key,count in [('train',520,TRAIN),('valid',521,VALID)]:
        batch = logs(seed,key,count,nets,g,actions,prev[part+'_hash'])
        assert np.array_equal(digest(*batch[1:]),d[part+'_hash'])
        assert len(batch[1])==2*count*len(KNOWN)
        data.append(batch)
    return d['final'],hashlib.sha256(path.read_bytes()).hexdigest(),data


def spending(seed,theta,train,valid):
    route = a.counts(a.masks(theta,32))
    if min(route[:2])==0:
        return {}
    def labels(batch):
        tasks,idx,hits,x,ep = batch
        return x,tasks.value(32,*route)[idx,hits[:,2]],ep
    x,y,_ = labels(train)
    net,trace = learn.fit(seed,x,y)
    return dict(**net,**trace,validation=learn.evidence(net,*labels(valid),VALID*len(KNOWN)))


def job(args):
    row,mode = args
    seed = int(row['seed'])
    start,base,(train,valid) = package(seed)
    summary,feedback = make_summary(train)
    payout,episodes,unknown = admission(train,valid,summary)
    routes,x,y = examples(seed,summary,feedback)
    results = dict(start=start,examples=routes,features=x,labels=y,
                   train_hash=digest(*train[1:]),valid_hash=digest(*valid[1:]))
    features = lambda *z:summary(*z)[0]
    models = {}
    for i,arm in enumerate(c.ARMS):
        short = arm=='short'
        model = None if arm=='old' else c.fit(seed,x,y[:,i])
        models[arm] = model
        if model:
            results.update({arm+'_model_'+k:v for k,v in model.items()})
        theta,trail,score = c.search(seed,start,features,model)
        old,new = episodes(start,short),episodes(theta,short)
        delta = new-old
        se = delta.std(ddof=1)/np.sqrt(len(delta))
        adopt = delta.mean()>3*se
        final = theta if adopt else start
        record = dict(proposal=theta,final=final,trail=trail,scores=score,
                      evidence=np.array([old.mean(),new.mean(),delta.mean(),se,float(adopt)]))
        results.update({arm+'_'+k:v for k,v in record.items()})
        if adopt:
            gate = spending(seed,final,train,valid)
            results.update({arm+'_gate_'+k:v for k,v in gate.items()})
    # Audit probes are generated only after all choices have been frozen.
    diagnostics = []
    for m in a.PREFIX:
        for d in range(1,m):
            z = (d,1,0)
            obs = features(m,*z)
            diagnostics.append([m,d,obs[0],*[payout(m,z,s).mean() for s in (False,True)],
                          *[c.utility(models[k],obs[None,:])[0] for k in c.ARMS[:3]]])
    results['probes'] = np.array(diagnostics)
    meta = dict(row=row,base=base,unknown=unknown,blocks=[len(train[1]),len(valid[1])],bits=32)
    path = ROOT/f'artifacts/goal_{seed}.zip'
    if mode=='fit':
        save(path,meta,results)
    h,r = read(path)
    assert h==meta
    same(results,r)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for line in pool.map(job,[(row,mode) for row in COHORT]):
            print(line,flush=True)
