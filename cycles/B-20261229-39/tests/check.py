"""Recompute the primary gate without the scoring module and audit information flow."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.special import expit
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from run39 import read,COHORT,play,N,SCENES,POLICIES

with (root/'results/systems.csv').open() as f:
    verdicts=list(csv.DictReader(f))
assert len(set(s['seed'] for s in verdicts))==len(COHORT)==24
for s,row in zip(verdicts,COHORT):
    seed=int(row['seed'])
    assert int(s['seed'])==seed==int(row['parent'])+1000000
    g=int(row['g'])
    meta,a=read(root/f'artifacts/clock_{seed}.zip')
    assert meta['scenes']==SCENES and meta['policies']==POLICIES
    act=a['act']
    assert act.shape==(7,6,512,26) and act.min()>=0 and act.max()<g
    old=a['old']
    assert (act[:,:,:,:4]==old[:,None]).all()
    assert (act[:,:,:,20:]==act[:,:,:,20,None]).all()
    assert (act[1]==old[:,None]).all()
    assert (act[5]==act[0,1]).all()
    assert (act[0,0,:,:5]==act[0,1,:,:5]).all()
    event=a['event']
    assert not event[1].any()
    assert (event[0].sum(-1)==1).all() and (event[0]==event[0,:,:1]).all()
    assert not event[0,np.arange(N),:,old].any() and event[2,np.arange(N),:,old].all()
    assert (event[3].sum(-1)==1).all()
    for k,period in [(4,g-1),(5,g+1)]:
        flat=event[k].reshape(N,-1)
        assert np.all(flat[:,:period].sum(1)==1) and np.array_equal(flat[:,period:],flat[:,:-period])
    sensor=a['reading']
    assert ((sensor[0]==sensor[1])|event[0]).all()
    assert (sensor[0]>=sensor[1]).all()
    m={k:a[k][0] for k in ('w','b','v','c')}
    predicts=[]
    for k in range(6):
        # Flip every unobserved potential reading, including skipped points in the past.
        slots=act[0,k]
        y=~sensor[k]
        ii=np.arange(N)[:,None],np.arange(26),slots
        y[ii]=sensor[k][ii]
        b,q=play(g,old,y,a['random'],'net',m)
        assert np.array_equal(b,slots) and np.array_equal(q[:,-1],a['pred'][k])
        predicts.append((q[:,-1].max(1)-q[np.arange(N),-1,old])>=.35)
        # Reconstruct the forecasts directly from a dense two-channel lag vector.
        ids=np.arange(24)
        measured=slots[:24,:20]+np.arange(20)*g
        bit=sensor[k,ids[:,None],np.arange(20),slots[:24,:20]]
        x=np.zeros((24,g,42*g))
        lag=20*g+np.arange(g)[:,None]-1-measured[:,None,:]+21*g*bit[:,None,:].astype(int)
        x[ids[:,None,None],np.arange(g)[:,None],lag]=1.
        forecast=expit(np.tanh(x@m['w']+m['b'])@m['v']+m['c'])
        assert np.allclose(forecast,a['pred'][k,:24],rtol=0,atol=1.e-12)
    hit=np.take_along_axis(event[None],act[...,None],axis=-1)[...,0]
    free=hit[0,0,:,4:20]
    for i,first in enumerate(free.argmax(1)):
        stop=first+5 if free[i].any() else 26
        assert np.array_equal(act[0,0,i,:stop],act[0,1,i,:stop])
    final=hit[:,0,:,20:].mean((1,2))
    plus=sensor[0,np.arange(N),20:,act[0,0,:,20]].sum(1)
    base=sensor[0,np.arange(N),20:,old].sum(1)
    success=(predicts[0]&free.any(1)&(hit[0,0,:,20:].sum(1)>=4)&(plus-base>=3)).mean()
    ok=all([success>=.6,free.any(1).mean()>=.8,final[0]-max(final[2],final[5])>=.40,
            predicts[1].mean()<=.15,predicts[3].mean()<=.15,hit[0,2,:,20:].mean()>=.8,
            abs(hit[0,3,:,4:20].mean()-1/g)<=.02])
    assert abs(float(s['diagnosis'])-success)<1.e-9 and int(s['passed'])==ok
print('OK 24 verdicts; 73728 observed trajectories rechecked with all skipped readings inverted; 12288 coupled prefixes; dense forecasts agree')
