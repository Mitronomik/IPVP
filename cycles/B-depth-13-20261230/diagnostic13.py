"""Descriptive decomposition after the primary readout. No new test or decision gate."""
import json
from pathlib import Path
import sys
import numpy as np
from audit13 import outcomes,read,subset,design


def counts(records):
    chosen,other = [],[]
    switched = []
    saturation = []
    exposure = []
    for case,data in records:
        x = design(case)
        missing = x[...,-1].sum()
        assert missing==0
        weights = subset(case,'model')
        assert weights['x_std'][-1]==1e-10
        x[...,-1]=1.
        hidden = []
        for v in [-1,0,1]:
            x[...,-2] = v
            u = ((x-weights['x_mean'])/weights['x_std']).astype(np.float32)
            logits = u @ weights['0.weight'].T+weights['0.bias']
            hidden.append(np.tanh(logits))
        saturation.append(float(abs(np.asarray(hidden)).min()))
        exposure.append(float(case['artificial'][...,1].mean()))
        gain = outcomes(dict(**case,**data))
        first,second = gain[:,:,0],gain[:,:,1]
        clean,broken = case['buy'][:,:,0],case['buy'][:,:,1]
        chosen.append(np.where(clean,first,second))
        other.append(np.where(clean,second,first))
        switched.append(clean!=broken)
    d = np.asarray(switched)
    y,z = np.asarray(chosen)[d],np.asarray(other)[d]
    return dict(pairs_differ=len(y),preferred_better=int((y>z).sum()),
                better_but_negative=int(((y>z)&(y<0)).sum()),
                better_and_positive=int(((y>z)&(y>0)).sum()),
                selected_positive=int((y>0).sum()),other_positive=int((z>0).sum()),
                min_synthetic_abs_tanh=min(saturation),synthetic_missing_buy_rate=exposure)


def breakdown(records):
    out = {}
    for w,world in enumerate(('base','held')):
        for h,horizon in enumerate((128,4096)):
            values = []
            for data,trial in records:
                pay = data['buy'][w,:,:,h]
                deltas = outcomes(dict(**data,**trial))[w,:,:,h]
                t = trial['totals'][w,...,:3].sum(-1)
                returns = -(t[...,0]+t[...,h+1]).mean(1)/(128+horizon)
                f = data['a'][w,:,h]
                improvement = (returns[:,1]-returns[:,0])*f
                values.append(dict(F_count=int(f.sum()),archive_G=improvement.mean(),
                                   B_A=(pay[:,:2]*deltas[:,:2]).mean(),
                                   **{c+'_count':int(pay[:,i].sum()) for i,c in enumerate(('clean','shuffled','partial'))},
                                   **{c+'_good':int((pay[:,i]&(deltas[:,i]>0)).sum()) for i,c in enumerate(('clean','shuffled','partial'))}))
            out[world+'_'+str(horizon)] = {k:sum(r[k] for r in values) if k.endswith(('_count','_good'))
                                          else float(np.mean([r[k] for r in values])) for k in values[0]}
    return out


if __name__=='__main__':
    root = Path(sys.argv[1])
    records = [(read(root/f'lock{s}.npz'),read(root/f'line{s}.npz')) for s in range(53001,53014)]
    print(json.dumps(dict(**counts(records),by_world=breakdown(records)),indent=2,allow_nan=False))

