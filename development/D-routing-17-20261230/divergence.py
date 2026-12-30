"""Descriptive only. Compare the first changed route on a shared prefix."""
import json
from pathlib import Path
import sys
import numpy as np


def describe(path):
    with np.load(Path(path)/'test.npz',allow_pickle=False) as archive:
        log,prior = archive['log'],archive['prior']
    full = log[:,0]
    available = full[:,1:,0]<12
    loss = .8*log[...,9]+.2*log[...,10]+5.e-10*log[...,11]
    output = dict(available=available.sum(axis=0).tolist())
    for col,name in ((4,'frozen'),(5,'lag')):
        other = log[:,col]
        groups = {}
        for i in range(len(log)):
            different = np.flatnonzero(full[i,:,2]!=other[i,:,2])
            t = int(different[0]) if len(different) else 5
            both = log[i,[0,col],:t]
            # The adaptation feedback differs, even if the executed paths match.
            np.testing.assert_array_equal(np.delete(both[0],8,axis=-1),np.delete(both[1],8,axis=-1))
            if t==5:
                continue
            assert t>0
            np.testing.assert_array_equal(prior[i,0,t],prior[i,col,t])
            a,b = (int(r[i,t,2]) for r in (full,other))
            key = 'FGT'[a]+'/'+'FGT'[b]
            immediate = loss[i,col,t]-loss[i,0,t]
            total = (loss[i,col]-loss[i,0]).mean()
            reward = full[i,t,7]-other[i,t,7]
            groups.setdefault(key,[]).append((reward,immediate,total))
        report = {}
        for k,items in sorted(groups.items()):
            r,x,y = np.array(items).T
            report[k] = dict(lines=len(items),reward_wins=int((r>0).sum()),
                             exam_wins=int((x>0).sum()),net_wins=int((y>0).sum()),
                             reward_mean=r.mean(),exam_mean=x.mean(),net_mean=y.mean(),
                             overall_contribution=y.sum()/len(log))
        net = sum(q['overall_contribution'] for q in report.values())
        np.testing.assert_allclose(net,(loss[:,col]-loss[:,0]).mean(),rtol=0,atol=1.e-15)
        output[name] = report
    return output


if __name__=='__main__':
    print(json.dumps(describe(sys.argv[1]),indent=2,allow_nan=False))
