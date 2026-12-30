"""Exploratory post-hoc partition by benefit available to a hindsight observer."""
from pathlib import Path
import json
import numpy as np
from run_value import read
from value03 import OVER,MODES


def partition(d):
    mask=d['kind']==1
    e=d['mse'][mask]
    idx=d['decision'][mask][:,1]
    variable=np.ptp(e,axis=1)>1.e-10
    opportunity=e[:,0]-e.min(1)>1.e-10
    got_cost=d['cost'][mask]
    show={}
    for name,q in [('could_improve_R',opportunity),('could_only_tie_or_hurt_R',variable&~opportunity),
                   ('indistinguishable',~variable)]:
        per=e[q]
        actual=per[:,0,None]-per[:,1:]
        pred=d['gain'][mask][q][:,1:]
        modes={}
        for j,policy in enumerate(MODES[:-1]):
            take=idx[q,j]
            ids=(np.arange(len(take)),take)
            mse=per[ids]
            net=mse+.003*(got_cost[q][ids]+OVER[j])/1.e6
            gain=per[:,0]-mse
            modes[policy]=dict(routes=np.bincount(take,minlength=3).tolist(),
                improved=int((gain>1.e-10).sum()),hurt=int((gain< -1.e-10).sum()),
                mse=float(mse.mean()),loss_with_price=float(net.mean()),
                raw_gain_sum=float(gain.sum()))
        show[name]=dict(count=len(per),distinct_trajectories=int(q.reshape(36,96).any(1).sum()),
            hindsight_mse=float(per.min(1).mean()),available_gain_sum=float((per[:,0]-per.min(1)).sum()),
            zero_forecast_error=float((actual**2).mean()),estimated_forecast_error=float(((actual-pred)**2).mean()),
            policies=modes)
    return show


if __name__=='__main__':
    print(json.dumps(partition(read(Path('results'))),indent=2,allow_nan=False))
