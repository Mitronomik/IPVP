"""Exploratory paired diagnostics after opening the registered experiment."""
from pathlib import Path
import json,csv,sys
import numpy as np


def ci(z):
    x=np.asarray(z)
    m=x.mean()
    h=2.178813*x.std(ddof=1)/np.sqrt(13)
    return [m,m-h,m+h]


def run(folder):
    with (folder/'lines.csv').open() as f:
        rows=list(csv.DictReader(f))
    out={}
    for ch in ('full','rare','late','both','none'):
        g=[row for row in rows if row['channel']==ch]
        def obs(key,channel=ch):
            return np.array([float(r[key]) for r in rows if r['channel']==channel])
        fail={}
        for key,minval in [('before',1.8),('back',1.8),('down',1.8),('loss_17_pair',.40),
                           ('restore_17_pair',.40),('vs_blind',.003),('vs_best',.003)]:
            v=obs(key)
            fail[key]=int((v>minval if key=='down' else v<minval).sum())
        assert len(g)==13
        out[ch]=dict(net_minus_same_weights_empty=ci(obs('net')-obs('net','none')),
                     net_minus_rule_per_mac=ci(obs('vs_rule')*288/272),failed_lines=fail)
    out['factors']=dict(
        rare_minus_late=ci(obs('net','rare')-obs('net','late')),
        full_minus_rare=ci(obs('net','full')-obs('net','rare')),
        late_minus_both=ci(obs('net','late')-obs('net','both')),
        rare_minus_both=ci(obs('net','rare')-obs('net','both')))
    # In the main channel, distinguish packet difference from informative score difference.
    counts=np.zeros((2,2,4),int)
    for path in sorted(folder.glob('line*.npz')):
        with np.load(path,allow_pickle=False) as z:
            p,y,rare,idx,cuts=z['p'][...,0],z['y'],z['rare'],z['choices'][3,...,0],z['cuts']
        for k in (0,1):
            time=cuts[:,k]
            packet=(y[k+1]!=y[0])&rare
            usable=packet&(p!=.5)
            for i,step in enumerate((8,24)):
                t=time+step-1
                seen=np.arange(128)<=t[:,None]-7
                no_packet=~(seen&packet).any(1)
                no_score=~(seen&usable).any(1)
                j=np.arange(len(t))
                switched=idx[0,j,t]!=idx[k+1,j,t]
                assert not (no_score & switched).any()
                counts[k,i]+=np.array([len(t),no_packet.sum(),no_score.sum(),switched.sum()])
    out['both_details']=counts.tolist()
    return out


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2,allow_nan=False))
