"""B-depth-10. Fit only tariff-indexed intercepts, freeze every line, then evaluate."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch

OLD = Path(__file__).resolve().parents[1] / 'B-depth-09-20261229'
if not OLD.exists():
    OLD = OLD.parent/'depth9'
sys.path.insert(0,str(OLD))
import depth9 as d9

d4,d5,d6 = d9.d4,d9.d5,d9.d6
T, K = d9.T, d5.K
SEEDS = tuple(range(50001,50014))
ARMS = ('adaptive','global','split','joint','flat','rule','teacher','O','local','local_global',
        'low_bias','mid_bias','high_bias')
WIDTH = np.array([4,4,4,4,4,0,24,0,4,4,4,4,4])
PRICES = ('low','mid','high','all')
GRID = np.array([0]+[v for k in range(1,51) for v in (k,-k)],dtype=float)/500
CONDITIONS = ('source','local')
KEYS = ('adaptive','global','local','local_global')


def load(key):
    core,hc = d4.load_core(key-8000)
    mentor,params,ht = d6.teacher(key-4000)
    path = OLD/'results'/f'line{key}.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert f'{digest}  results/{path.name}' in (OLD/'SHA256SUMS').read_text().splitlines()
    with np.load(path,allow_pickle=False) as z:
        assert str(z['core_digest'])==hc and str(z['teacher_digest'])==ht
        nets = {a:d6.restore(z,a+'_',4) for a in ('split','joint','flat')}
        weights = {k:z[k] for k in z if k.startswith(('split_','joint_','flat_')) and
                   k.endswith(('.weight','.bias'))}
    for layer in (0,1):
        for k,m in nets[('split','joint')[layer]][1].state_dict().items():
            assert torch.equal(m,nets['flat'][1].state_dict()[k])
    nets['teacher'] = mentor
    weights.update(core_digest=np.array(hc),teacher_digest=np.array(ht),
                   model_digest=np.array(digest),key=np.array(key),params=params)
    return core,nets,params,weights


def run_probes(split,x,offer,p):
    scores,proposals,forced = [],[],[]
    for t in T:
        f = d5.before(x,p[:,0],offer,t)
        values = split[0](f).numpy()
        a = np.where(values[:,1]>=0,1,2).astype('int8')
        observed = p[np.arange(len(x)),a]
        g = d5.after(f,p[:,0],a,observed)
        again = split[1](g).numpy().ravel()>0
        scores.append(values[:,0])
        proposals.append(a)
        forced.append(np.where(again,3,a))
    return dict(score=np.column_stack(scores),proposal=np.column_stack(proposals),
                forced=np.column_stack(forced).astype('int8'))


def draw(seed,stage,n,core,split):
    x,y,k,fresh = d9.observations(seed,stage,n)
    p = d5.forecast(core,x,k,fresh)
    return dict(x=x,y=y,offer=k,fresh=fresh,p=p,**run_probes(split,x,k,p))


def probe_advantage(p,y,forced):
    # A probe always buys the proposed action. No unchosen resource label is used.
    errors = (p.astype(float)-y[:,None])**2
    selected = np.take_along_axis(errors,forced,axis=1)
    return errors[:,0:1]-selected-T*K[forced]-.010*4*15/288


def fit(score,delta):
    assert score.shape==delta.shape and score.shape[1]==3
    assert np.isfinite(score).all() and np.isfinite(delta).all()
    # GRID order specifies the tie break. Equal effective decisions give identical sums.
    curve = np.array([((score.astype(float)>b)*delta).mean(axis=0) for b in GRID])
    by_price = GRID[np.argmax(curve,axis=0)]
    common = np.full(3,GRID[np.argmax(curve.mean(1))])
    return np.stack((by_price,common)),curve


def calibrate(seed,key,small):
    core,nets,params,data = load(key)
    data.update(seed=np.array(seed),grid=GRID,tariffs=T)
    learned = []
    for name,stage in zip(CONDITIONS,(11,13)):
        d = draw(seed+100000,stage,256 if small else 4096,core,nets['split'])
        b,curve = fit(d['score'],probe_advantage(d['p'],d['y'],d['forced']))
        learned.append(b)
        data[name+'_curve'] = curve
        data.update({name+'_'+k:v for k,v in d.items()})
    data['bias'] = np.vstack(learned)
    return data


def decisions(nets,params,d,bias):
    x,k,p = d['x'],d['offer'],d['p']
    a = d['forced']
    s = d['score'].astype(float)
    cols = {name:(s>b)*a for name,b in zip(KEYS,bias)}
    for name,b in zip(ARMS[-3:],bias[0]):
        cols[name] = (s>b)*a
    cols.update(split=(s>0)*a,O=np.zeros_like(a))
    for arm in ('joint','flat','teacher'):
        cols[arm] = np.column_stack([d5.choose(*nets[arm],x,p,k,t)[0][:,0] for t in T])
    cols['rule'] = np.column_stack([d6.rule(x,k,p,v) for v in params])
    return np.stack([cols[k] for k in ARMS],axis=2).astype('int8')


def policy_metrics(p,y,plans):
    quota = K[plans].astype(float)
    errors = (p.astype(float)-y[:,None])**2
    mse = np.take_along_axis(errors[:,None,:],plans,axis=2)
    hit = (mse<.25).astype(float)+.5*(mse==.25)
    expense = quota*T[None,:,None]
    reward = .24-mse-expense
    management = (13+15*(plans>0))*WIDTH*.010/288
    return dict(mse=mse,accuracy=hit,quota=quota,cost=expense,pay=(plans>0).astype(float),
                excess=np.maximum(0,quota-quota[:,:,6:7]),reward=reward,management=management,
                charged=reward-management)


def summarize(seed,panel,d,bias):
    plans = d['choices']
    metrics = policy_metrics(d['p'],d['y'],plans)
    rows,details = [],[]
    for j,price in enumerate(PRICES):
        sl = slice(j,j+1) if j<3 else slice(0,3)
        info = dict(seed=seed,panel=panel,price=price)
        policies = {}
        for i,k in enumerate(ARMS[:10]+('permuted',)):
            col = slice(i,i+1) if k!='permuted' else slice(10,13)
            policies[k] = {m:v[:,sl,col].mean() for m,v in metrics.items()}
            details.append(dict(**info,arm=k,**policies[k]))
        a = policies['adaptive']
        r = {f'vs_{k}':a['charged']-v['charged'] for k,v in policies.items() if k!='adaptive'}
        for key in ('split','global'):
            o = policies[key]
            for m in ('mse','cost','management','quota','excess','pay'):
                r[m+'_change_'+key] = a[m]-o[m]
            orig = plans[:,sl,ARMS.index(key)]>0
            active = plans[:,sl,0]>0
            r['added_'+key] = (active & ~orig).mean()
            r['removed_'+key] = (~active & orig).mean()
            assert abs(r['vs_'+key]+sum(r[m+'_change_'+key] for m in ('mse','cost','management')))<1e-12
        r['local_vs_global_local'] = policies['local']['charged']-policies['local_global']['charged']
        r['local_vs_split'] = policies['local']['charged']-policies['split']['charged']
        r['different'] = int(np.ptp(bias[0])>0 and r['added_global']+r['removed_global']>0)
        rows.append(dict(**info,**r))
    return rows,details


def combine(rows):
    panels = {}
    for panel,_,_ in d9.PANELS:
        panels[panel] = {}
        for price in PRICES:
            g = [r for r in rows if r['panel']==panel and r['price']==price]
            assert tuple(r['seed'] for r in g)==SEEDS
            estimates = {k:d4.ci([r[k] for r in g]) for k in g[0]
                         if k not in ('seed','panel','price','different')}
            panels[panel][price] = dict(estimates=estimates, wins=int(sum(r['vs_split']>0 for r in g)),
                                        different=sum(r['different'] for r in g))
    held = panels['held']
    def low(key,price='all',panel='held'):
        return panels[panel][price]['estimates'][key][1]
    controls = dict(high_gain=low('vs_split','high')>0,
                    wins=held['high']['wins']>=10,
                    mse_guard=held['high']['estimates']['mse_change_split'][2]<.002,
                    overall_gain=low('vs_split')>0,base_guard=low('vs_split','all','base')>-.002,
                    low_guard=low('vs_split','low')>-.002,mid_guard=low('vs_split','mid')>-.002)
    tariff = dict(high_vs_global=low('vs_global','high')>0,overall_vs_global=low('vs_global')>0,
                  permuted=low('vs_permuted')>0,different=held['all']['different']>=10)
    competitors = {k+'_'+v:low('vs_'+k,v)>0 for k in ('joint','flat','rule') for v in ('all','high')}
    calibration = all(controls.values())
    primary = calibration and all(tariff.values())
    return dict(calibration=calibration,primary=primary,practical=primary and all(competitors.values()),
                checks=dict(calibration=controls,tariff=tariff,competitors=competitors),panels=panels)


def save_npz(path,data,verify):
    if verify:
        with np.load(path,allow_pickle=False) as z:
            assert set(z.files)==set(data)
            for k,v in data.items():
                np.testing.assert_array_equal(v,z[k],strict=True)
    else:
        with path.open('xb') as f:
            np.savez_compressed(f,**data)


def table(path,rows,verify):
    out = io.StringIO()
    writer = csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    d9.save(path,out.getvalue(),verify)


def run(folder,verify=False,smoke=False):
    if not __debug__:
        raise RuntimeError('Assertions required')
    d5.prev.setup()
    if not verify:
        folder.mkdir(exist_ok=False)
    pairs = ((950010,49001),) if smoke else tuple(zip(SEEDS,d9.SEEDS))
    report,locks = [],{}
    for seed,key in pairs:
        data = calibrate(seed,key,smoke)
        save_npz(folder/f'cal{seed}.npz',data,verify)
        b = data['bias'].copy()
        b.setflags(write=False)
        locks[seed] = b
        for arm,bias in zip(KEYS,b):
            report.append(dict(seed=seed,arm=arm,low=bias[0],mid=bias[1],high=bias[2]))
    table(folder/'frozen.csv',report,verify)
    fingerprint = hashlib.sha256((folder/'frozen.csv').read_bytes()).hexdigest()
    print('All biases frozen before test generation',fingerprint,flush=True)
    rows,details = [],[]
    for seed,key in pairs:
        core,nets,params,_ = load(key)
        bias = locks[seed]
        block = dict(seed=np.array(seed),key=np.array(key),tariffs=T,bias=bias,
                     frozen=np.array(fingerprint))
        for panel,stage,n in d9.PANELS:
            d = draw(seed,stage,256 if smoke else n,core,nets['split'])
            d['choices'] = decisions(nets,params,d,bias)
            summary,extra = summarize(seed,panel,d,bias)
            rows.extend(summary)
            details.extend(extra)
            block.update({panel+'_'+k:v for k,v in d.items()})
        save_npz(folder/f'line{seed}.npz',block,verify)
        print(seed,'verified' if verify else 'complete',flush=True)
    assert hashlib.sha256((folder/'frozen.csv').read_bytes()).hexdigest()==fingerprint
    stats = combine(rows) if not smoke else dict(smoke=True)
    versions = dict(python=platform.python_version(),machine=platform.machine(),
                    torch=str(torch.__version__),numpy=np.__version__,threads=torch.get_num_threads(),
                    policies=ARMS,tariffs=T.tolist(),width=WIDTH.tolist(),panels=d9.PANELS,
                    bias_order=KEYS)
    for name,obj in [('summary',stats),('versions',versions)]:
        d9.save(folder/(name+'.json'),json.dumps(obj,indent=2,allow_nan=False)+'\n',verify)
    table(folder/'lines.csv',rows,verify)
    for panel,_,_ in d9.PANELS:
        table(folder/f'policies_{panel}.csv',[r for r in details if r['panel']==panel],verify)
    print({k:v for k,v in stats.items() if k!='panels'})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    run(args.destination,args.verify,args.smoke)
