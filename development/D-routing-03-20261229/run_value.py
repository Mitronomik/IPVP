"""Generate the three price panels, resample independent lives and apply the protocol."""
from pathlib import Path
import argparse,json
import numpy as np
from value03 import life,sources,stack,SERIES,LIVES,BLOCK,RATES,OVER,MODES,rng

KINDS=('single','pair','absent','noise')
LIMIT=1.e-10


def read(folder):
    blocks=[]
    for series in SERIES:
        for i in range(0,LIVES,BLOCK):
            with np.load(folder/f'{series}_{i:02d}.npz',allow_pickle=False) as z:
                blocks.append(dict(z))
    return {k:np.concatenate([z[k] for z in blocks]) for k in blocks[0]}


def take(a,ids):
    return np.take_along_axis(a,ids[...,None],-1)[...,0]


def aggregate(z):
    n=len(z['seeds'])
    k=z['kind']
    assert len(np.unique(z['seeds']))==9*n
    assert np.all([(k==i).sum(-1).min()==(k==i).sum(-1).max()==c for i,c in enumerate([24,24,12,12])])
    for v in z.values():
        if v.dtype.kind=='f':
            assert np.isfinite(v).all()
    assert n%3==0
    m=n//3
    draws=rng(SERIES[0],931).integers(m,size=(20000,3,m))
    draws=(draws+np.arange(3)[None,:,None]*m).reshape(-1,n)
    def report(gain):
        paired=gain.reshape(n,-1).mean(1)
        means=paired.reshape(3,m).mean(1)
        return dict(mean=float(paired.mean()),by_series=means.tolist(),
                    wins=int((means>0).sum()),
                    ci95=np.percentile(paired[draws].mean(1),[2.5,97.5]).tolist())
    p=k==1
    r=z['mse'][...,0]
    better=r-z['mse'].min(-1)>LIMIT
    target=r[...,None]-z['mse'][...,1:]
    predicted=z['gain'][...,1:]
    error=(predicted-target)**2
    forecast=report((target**2-error)[p])
    forecast.update(zero_mse=float((target**2)[p].mean()),predicted_mse=float(error[p].mean()),
                    opportunities=int(better[p].sum()),contrasts=int((np.ptp(z['mse'],axis=-1)[p]>LIMIT).sum()))
    train=dict(windows=int(z['pool_kind'].size),
               informative=int((np.ptp(z['pool_feedback'],axis=-1)>LIMIT).sum()),
               distinct_searches=int(z['pool_distinct'].sum()),
               cost=int(z['pool_actual'].sum()))
    panels=[]
    tests={}
    for j,t in enumerate(RATES):
        choices=z['decision'][...,j,:]
        oracle=(z['mse']+z['cost']*t/1.e6).argmin(-1)
        policies,losses={},{}
        for a,name in enumerate(MODES):
            idx=oracle if name=='oracle' else choices[...,a]
            mse=take(z['mse'],idx)
            cost=take(z['cost'],idx)
            loss=mse+(cost+OVER[a])*t/1.e6
            losses[name]=loss[p]
            policies[name]=dict(mse={label:float(mse[k==i].mean()) for i,label in enumerate(KINDS)},
                net_pair=float(loss[p].mean()),net_all=float(loss.mean()),
                routes=np.bincount(idx[p],minlength=3).tolist(),
                graph_cost_pair=float(cost[p].mean()),overhead=int(OVER[a]),
                strict=int(take(z['strict'],idx)[p].sum()),
                improved=int(((r-mse)[p]>LIMIT).sum()),worsened=int(((mse-r)[p]>LIMIT).sum()),
                missed=int((better & p & (r-mse<=LIMIT)).sum()))
        gains={name:report(x-losses['V']) for name,x in losses.items() if name!='V'}
        panels.append(dict(rate=float(t),policies=policies,gains=gains))
        if j==1:
            for name in ('R','cheap','blind','shuffled'):
                g=gains[name]
                tests['net_vs_'+name]=bool(g['ci95'][0]>0 and g['wins']>=2)
            for label in KINDS:
                tests['raw_'+label]=policies['V']['mse'][label]<=1.05*policies['R']['mse'][label]
    cost_drop=1-panels[2]['policies']['V']['graph_cost_pair']/panels[0]['policies']['V']['graph_cost_pair']
    tests.update(forecast=forecast['ci95'][0]>0,sufficient=forecast['opportunities']>=30,
                 cost_response=cost_drop>=.01)
    return dict(passed=all(tests.values()),criteria=tests,training=train,
                forecast=forecast,cost_drop=cost_drop,panels=panels)


def run(folder,verify):
    if not __debug__:
        raise RuntimeError('Assertions required')
    sources()
    if not verify:
        folder.mkdir(exist_ok=False)
    for series in SERIES:
        for i in range(0,LIVES,BLOCK):
            path=folder/f'{series}_{i:02d}.npz'
            block=stack([life(series,j) for j in range(i,i+BLOCK)])
            if verify:
                with np.load(path,allow_pickle=False) as saved:
                    assert set(block)==set(saved.files)
                    for key,v in block.items():
                        np.testing.assert_array_equal(v,saved[key],strict=True,err_msg=key)
            else:
                with path.open('xb') as f:
                    np.savez_compressed(f,**block)
            print(series,i,len(block),'arrays',flush=True)
    summary=aggregate(read(folder))
    path=folder/'summary.json'
    body=json.dumps(summary,indent=2,allow_nan=False)+'\n'
    if verify:
        assert path.read_text()==body
        print('Exact replay matched all arrays and summary.json')
    else:
        with path.open('x') as out:
            out.write(body)
    print(summary['criteria'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    run(a.folder,a.verify)
