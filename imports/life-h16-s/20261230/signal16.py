"""One requested trial, full feedback versus matched masked readouts. H16-S."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]/'life-h16'/'20261230'
if not BASE.is_dir():
    BASE = HERE.parent/'life16'
for file,sha in [('life16.py','ae55d2056e522f507295ac36ef5810de1bfd7b3edfc5dc056d09ba88906b799c'),
                 ('results/train.npz','11cfa7440190d887fbefcec672870b7f1017a14b26fe7fb723512cd196e356f0'),
                 ('results/models.npz','9f24d323ec6d35b14b3763b89848722e4b4f9a119eb8079d794473a22493e0c1')]:
    if hashlib.sha256((BASE/file).read_bytes()).hexdigest()!=sha:
        raise ValueError(file)
sys.path.insert(0,str(BASE))
import life16 as s

MASK = {'parent':[-5,-4,-2,-1],'hidden':list(range(-7,0))}


def features(m,z,mask):
    normal = (z-m['center'])/m['scale']
    normal[...,mask] = 0.
    return np.concatenate([normal,np.tanh(normal @ m['hidden'])],-1)


def refit(m,z,y,mask):
    a = features(m,z,mask)
    a = a.reshape(-1,a.shape[-1])
    y = y.reshape(-1,1)
    centered = a-a.mean(0)
    w = np.linalg.solve(centered.T @ centered+8*np.eye(a.shape[1]),centered.T @ (y-y.mean(0)))
    return w,y.mean(0)-a.mean(0) @ w


def controls(models,data):
    y = s.cost(data)[:96]
    out = {}
    for stage in (2,3):
        z = s.inputs(data['x'][:96],stage,data['obs'][:96],data['probe'][:96,:,0])
        for name,mask in MASK.items():
            w,b = refit(models[stage],z,y[:,:,stage,0]-y[:,:,stage,1],mask)
            out[f'{name}_{stage}_w'],out[f'{name}_{stage}_b'] = w,b
    return out


def query(models,x,ask):
    gate = np.zeros(3)
    gate[:2] = s.predict(models[7],x)
    start = int(s.decide(gate[:2]))
    obs = trial = None
    if start==1:
        obs = ask('A')
        gate[2] = s.predict(models[5],s.inputs(x,1,obs))[0]
    if start==2 or gate[2]>0:
        trial = ask('T1')
    return start,gate,obs,trial


def outputs(models,heads,x,obs,trial):
    base = int(obs is not None)
    stage = 2+base
    z = s.inputs(x,stage,obs,trial)
    scores = [s.predict(models[stage],z)[0]]
    for name,mask in MASK.items():
        w,b = heads[f'{name}_{stage}_w'],heads[f'{name}_{stage}_b']
        scores.append((features(models[stage],z,mask) @ w+b)[0])
    scores.append(s.predict(models[base],s.inputs(x,base,obs))[0])
    return np.array(scores)


def line(args):
    index,models,heads = args
    source,num = 166101+index//64,index%64
    seed = source+1000
    start = s.h.prev.training_start(source,num)
    parent,rate = start['model'],start['lr']
    reserve = s.d0.concat(*(s.d0.split(s.life.observed(source,num,g),36,40) for g in (1,10,11,12)))
    d = dict(seeds=np.array([source,num,seed]),selected=np.zeros((8,2),dtype=np.int64))
    for k,n in [('x',14),('obs',3),('trial',7),('gate',3),('scores',4),('snapshots',332),('deployed',332)]:
        d[k] = np.zeros((8,n))
    d['ledger'] = np.zeros((8,2,2,6,4))
    for j,code in enumerate(s.SEQ):
        history = [s.d0.world(s.life.stream(seed,num,t+1,10),48,int(k)) for t,k in enumerate(code[:3])]
        x,model = s.h.prepare(parent,rate,history,reserve)
        e = s.Experiment(model,rate,seed,num,int(code[-1]))
        initial,gate,a,trial = query(models,x,e.ask)
        d['x'][j],d['gate'][j],d['selected'][j] = x,gate,[initial,int(trial is not None)]
        before = int(a is not None)
        if before:
            d['obs'][j] = a
        if trial is None:
            assert e.charged==e.fees[before]
            continue
        assert e.charged==e.fees[2+before] and 'T2' not in e.replies
        d['snapshots'][j],d['trial'][j] = e.snapshot,trial
        scores = outputs(models,heads,x,a,trial)
        d['scores'][j] = scores
        action = int(scores[0]>0)
        ledger = d['ledger'][j]
        ledger[1,action],d['deployed'][j] = e.deploy(before+2,action)
        ledger[1,1-action],_ = e.deploy(before+2,1-action)
        for act in (0,1):
            ledger[0,act],_ = e.deploy(before,act)
        np.testing.assert_array_equal(e.snapshot,s.h.pack(model))
    return d


def analyze(d):
    requested = d['selected'][...,1].astype(bool)
    assert requested.shape==(256,8) and np.all(d['ledger'][~requested]==0)
    costs = (d['ledger'][...,:3] @ np.array([.8,.2,5.e-10])).mean(-1)
    actions = (d['scores']>0).astype(int)
    i,j = np.indices(requested.shape)
    actual = costs[i,j,1,actions[...,0]]
    def count(q):
        return int(q.sum())
    rows = {}
    for k,name in enumerate(('parent','hidden','stop'),1):
        gap = costs[i,j,int(k!=3),actions[...,k]]-actual
        per_line = gap.mean(1)
        mean,se = per_line.mean(),per_line.std(ddof=1)/16
        half = student.ppf(.975,255)*se
        p = float(2*student.sf(abs(mean)/se,255)) if se else float(mean==0)
        changed = requested&(actions[...,k]!=actions[...,0])
        rows[name] = dict(mean=mean,low=mean-half,high=mean+half,p=p,adjusted=p,
                          series=per_line.reshape(4,64).mean(1).tolist(),
                          changed=count(changed),wins=count(gap>0),losses=count(gap<0))
    a,b = sorted((rows['parent'],rows['hidden']),key=lambda r:r['p'])
    a['adjusted'] = min(1.,a['p']*2)
    b['adjusted'] = max(a['adjusted'],b['p'])
    for row in rows.values():
        row['passed'] = bool(row['adjusted']<=.05 and row['low']>0 and sum(x>0 for x in row['series'])>=3)
    n,lines = count(requested),count(requested.any(1))
    coverage = n>=48 and lines>=24 and rows['parent']['changed']>=8
    primary = coverage and rows['parent']['passed'] and rows['hidden']['passed']
    return dict(n=n,lines=lines,after_A=count(requested&(d['selected'][...,0]==1)),
                growth=actions[requested].sum(0).tolist(),contrasts=rows,coverage=coverage,
                primary=primary,practical=primary and rows['stop']['passed'])


def main(out,workers):
    out.mkdir(exist_ok=False)
    with np.load(BASE/'results/models.npz',allow_pickle=False) as p:
        models = [{k:p[f'{i}_{k}'] for k in ('center','scale','hidden','w','b')} for i in range(8)]
    with np.load(BASE/'results/train.npz',allow_pickle=False) as d:
        heads = controls(models,dict(d))
    np.savez_compressed(out/'controls.npz',**heads)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(line,[(i,models,heads) for i in range(256)],chunksize=4))
    records = {k:np.stack([r[k] for r in results]) for k in results[0]}
    assert all(np.isfinite(v).all() for v in records.values())
    np.savez_compressed(out/'records.npz',**records)
    report = analyze(records)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(256,'lines',report['n'],'trials',report['primary'],report['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
