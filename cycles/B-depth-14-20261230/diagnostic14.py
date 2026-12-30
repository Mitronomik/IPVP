"""Descriptive decomposition by price, horizon, relative quality and missingness."""
from pathlib import Path
import json
import sys
import numpy as np
from audit14 import read,gains,equal


def diagnose(folder):
    g,b,cost=[],[],[]
    for s in range(54001,54014):
        z={**read(folder/f'lock{s}.npz'),**read(folder/f'line{s}.npz')}
        g.append(gains(z,[1.,.5,.1,.3]))
        b.append(z['buy'])
        t=z['totals'].mean(2)
        full=(t[...,:1,:]+t[...,1:,:])/np.array([256,4224])[:,None]
        a=np.where(z['a'][...,None],full[:,:,1],full[:,:,0])
        base=full[:,:,2:]-a[:,:,None]
        delta=np.repeat(base[:,:,:,None],4,axis=3)
        delta[...,1]-=t[:,:,2:,0,1,None,None]*(1-np.array([1.,.5,.1,.3])[:,None])/np.array([256,4224])
        cost.append(np.repeat(delta[:,:,:,None],2,axis=3))
    gain=np.stack(g)
    buy=np.stack(b)
    price=np.stack(cost)
    equal(gain,-price[...,:3].sum(-1))
    first=buy[...,:1,:]
    restart=~first&buy
    net=np.where(first,gain[...,:1,:],np.where(restart,gain,0))
    paid=np.where(first[...,None],price[...,:1,:,:],np.where(restart[...,None],price,0))
    equal(net,-paid[...,:3].sum(-1))
    repeated=np.broadcast_to(first,buy.shape)
    original=np.broadcast_to(gain[...,:1,:],gain.shape)
    summary=json.loads((folder/'summary.json').read_text())
    def group(index):
        v=net[index]
        bill=paid[index].reshape(-1,4).mean(0)
        first=repeated[index]
        later=restart[index]
        original_delta=original[index]
        last=gain[index]
        wrong_first=original_delta<0
        worthwhile=wrong_first&(last>0)
        def n(mask):
            return int(mask.sum())
        return dict(n=v.size,original_bought=n(first),last_recommended=n(buy[index]),
                    original_bad=n(wrong_first),stopped=n(wrong_first&~first),
                    restarted=n(later),restart_good=n(later&(last>0)),restart_bad=n(later&(last<0)),
                    opportunities=n(worthwhile),successful=n(worthwhile&later),
                    missed=n(~first&~later&(last>0)),first_missed_discount=n(first&(original_delta<last)),
                    bought_good=n(v>0),bought_bad=n(v<0),net=float(v.mean()),
                    withhold_forever=float(np.mean(first*original_delta)),benefit_restart=float(np.mean(later*last)),
                    always_wait=float(np.mean(buy[index]*last)),always_buy_last=float(last.mean()),
                    mse_delta=float(bill[0]),resource_delta=float(bill[1]),fee_delta=float(bill[2]),
                    count_delta=float(bill[3]))
    out={}
    for i,k in enumerate(('1.0','0.5','0.1','0.3')):
        idx=np.s_[:,:,:,:2,:,i,:]
        panel=group(idx)
        obj=summary['by_price'][k]
        equal(obj['net']['mean'],panel['net'])
        assert obj['second']==panel['restarted'] and obj['successful']==panel['successful']
        assert obj['good']==panel['bought_good'] and obj['bad']==panel['bought_bad']
        for field in ('opportunities','missed','n'):
            assert obj[field]==panel[field]
        out[k]=dict(main=panel,short=group(np.s_[:,:,:,:2,:,i,0]),
                    long=group(np.s_[:,:,:,:2,:,i,1]),clean=group(np.s_[:,:,:,0,:,i,:]),
                    shuffled=group(np.s_[:,:,:,1,:,i,:]),partial=group(np.s_[:,:,:,2,:,i,:]),
                    present=group(np.s_[:,:,:,:2,0,i,:]),absent=group(np.s_[:,:,:,:2,1,i,:]),
                    base=group(np.s_[:,0,:,:2,:,i,:]),held=group(np.s_[:,1,:,:2,:,i,:]))
    panels=np.s_[:,:,:,:2,:,:3,:]
    aggregate=group(panels)
    equal(aggregate['net'],summary['families']['practical']['off']['mean'])
    monotone=buy[...,[0,1,3,2],:].astype(int)
    violations=(np.diff(monotone,axis=-2)<0).any(-2)
    return dict(by_price=out,aggregate=aggregate,
                monotonicity=dict(episodes=violations[:,:,:,:2].size,
                                   violations=int(violations[:,:,:,:2].sum())))


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 -B diagnostic14.py RESULTS')
    print(json.dumps(diagnose(Path(sys.argv[1])),indent=2,allow_nan=False))
