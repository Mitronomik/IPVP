"""Exploratory paired bootstrap. Resample complete lives within each series."""
import numpy as np
import csv, json, sys
from pathlib import Path
out=Path(sys.argv[1])
with (out/'d_replay.csv').open() as f:
    data=[r for r in csv.DictReader(f) if r['kind']=='pair']
seeds=sorted(set(r['seed'] for r in data))
assert len(seeds)==3 and len(data)==3600
def values(method,field):
    v=np.zeros((3,10))
    for j,s in enumerate(seeds):
        for i in range(10):
            a=[float(r[field]) for r in data if r['rule']==method and r['seed']==s and int(r['life'])==i]
            assert len(a)==24
            v[j,i]=np.mean(a)
    return v
rng=np.random.default_rng(20261229)
idx=rng.integers(10,size=(20000,3,10))
def report(delta):
    samples=delta[np.arange(3)[None,:,None],idx].mean((1,2))
    bounds=np.quantile(samples,[0.025,0.975])
    return dict(mean=float(delta.mean()),interval=bounds.tolist(),means_by_series=delta.mean(1).tolist())
result={}
for method,ref in [('split','residual'),('split','learned'),('w8','learned'),('w4','learned')]:
    result[method+' vs '+ref]={
        'mse_reduction':report(values(ref,'mse')-values(method,'mse')),
        'strict_rate_gain':report(values(method,'strict')-values(ref,'strict'))}
(out/'paired.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
for k,v in result.items():
    print(k,v['mse_reduction'])
