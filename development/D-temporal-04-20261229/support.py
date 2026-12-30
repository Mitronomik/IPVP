"""Exploratory: check whether both messages occur at identical training features."""
import json,sys
from pathlib import Path
import numpy as np
from audit import recommend,embedding,data


def packed(x):
    return np.ascontiguousarray(x).view(np.dtype((np.void,x.dtype.itemsize*x.shape[1]))).ravel()


def summarize(base):
    records=[]
    for seed in range(840301,840314):
        tr=data(base/f'train_{seed}.npz')['history']
        l=recommend(tr)
        same=l==recommend(tr[:,-3:])
        keys=packed(embedding(tr,l))
        available=np.intersect1d(keys[same],keys[~same])
        d=data(base/f'events_{seed}.npz')
        test=packed(embedding(d['history'],d['long']))
        seen=np.isin(test,available)
        wrong=d['long']!=d['phase']
        change=d['checks'][:,0].astype(int)-d['checks'][:,1].astype(int)
        natural=d['recent']==d['long']
        item=dict(seed=seed,features_observed_with_both_messages=int(len(available)))
        for key,sub in [('L_wrong',wrong),('L_correct',~wrong)]:
            use=sub&seen
            item[key]=dict(total=int(sub.sum()),both_in_training=int(use.sum()),
                           switch_to_buy=int(((change==1)&use).sum()),
                           switch_to_keep=int(((change==-1)&use).sum()),
                           effect=float(change[use].mean()) if use.any() else None,
                           agree_total=int((sub&natural).sum()),
                           agree_covered=int((use&natural).sum()))
        records.append(item)
    pooled={}
    for key in ('L_wrong','L_correct'):
        z={k:sum(r[key][k] for r in records) for k in records[0][key] if k!='effect'}
        z['effect']=(z['switch_to_buy']-z['switch_to_keep'])/z['both_in_training'] if z['both_in_training'] else None
        pooled[key]=z
    return dict(records=records,pooled=pooled)


if __name__=='__main__':
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
