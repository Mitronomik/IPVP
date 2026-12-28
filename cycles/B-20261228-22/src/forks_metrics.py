"""22F. For each panel assess both evaluation goals without retraining."""
from pathlib import Path
import sys
import numpy as np
from cohort import POOL,ROOT
from model import read
from metrics import write,interval
from forks import TAGS

def scores(d):
    out={}
    r=np.arange(len(d['x']))
    for tag in TAGS:
        regime=tag.split('_')[0]
        if regime=='common':
            regime='gate'
        p=d['p_'+regime]
        value=np.stack([1.-p,p],axis=1)
        act=d[tag+'_act']
        peak=value.max(-1)
        chosen=np.take_along_axis(value,act[...,None],axis=-1)[...,0]
        exact=peak-chosen<=1.e-10
        graph=d[tag+'_effects']>.25
        true=d['graph']
        target=d['order'][:,3]
        pred=d[tag+'_tape'][-1][r,:,target]
        out.update({tag+'_'+k:v for k,v in dict(
            graph=(graph==true).all((1,2)).mean(),
            recall=graph[true].mean(),false_alarm=graph[~true].mean(),
            best=exact.mean(),both=exact.all(1).mean(),
            success=chosen.mean(),oracle=peak.mean(),mae=np.abs(p-pred).mean(),
            regret=(peak-chosen).mean(),gain=(chosen-value.mean(-1)).mean(),
            best_on=exact[:,1].mean(),best_off=exact[:,0].mean()).items()})
    for k in ('gate','xor'):
        for metric in ('best','graph','success'):
            out[k+'_vs_linear_'+metric]=out[k+'_deep_'+metric]-out[k+'_linear_'+metric]
        if k=='gate':
            out['gate_vs_common_success']=out['gate_deep_success']-out['common_deep_success']
        out[k+'_pass']=int(out[k+'_deep_graph']>=.7 and out[k+'_deep_best']>=.75 and
                      out[k+'_deep_gain']>=.15 and (k=='xor' or out['gate_vs_common_success']>=.15))
    return out

def summarize(dest):
    rows=[]
    for info in POOL:
        meta,d=read(ROOT/f"artifacts/forks_{info['seed']}.zip")
        assert all(meta[k]==v for k,v in info.items())
        rows.append(dict(**info,**scores(d)))
    write(dest/'forks_systems.csv',rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        for k in rows[0]:
            if k in POOL[0]:
                continue
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,k.endswith('_pass'))
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/'forks_summary.csv',summary)
    for r in rows:
        print(r['seed'],r['gate_pass'],r['xor_pass'],*[f"{r[k]:.4f}" for k in
            ('gate_deep_graph','gate_deep_best','xor_deep_graph','xor_deep_best')])

if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
