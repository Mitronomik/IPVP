"""Audit saved outcomes and inputs without relying on the training module or torch."""
from pathlib import Path
import csv,json,sys
import numpy as np


def data(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def recommend(z):
    seen=z[:,:,None]%4==np.arange(4)
    yes=np.sum(seen&(z[:,:,None]>=4),axis=1)
    no=seen.sum(1)-yes
    ll=yes*np.log(.8/.03)+no*np.log(.2/.97)
    recent=(seen*np.arange(1,z.shape[1]+1)[None,:,None]).max(1)
    return np.where(ll==ll.max(1,keepdims=True),recent,99).argmin(1)


def embedding(history,l):
    match=(history%4==l[:,None])
    hit=(history>=4)
    x=[]
    for n in [1,3,6,12]:
        flags=match[:,-n:]
        yes=hit[:,-n:]
        x.extend(v.sum(1)/n for v in (flags&yes,flags&~yes,flags,yes))
    x.append(1-((match&hit)*np.arange(1,13)).max(1)/12)
    for n in [1,2,3,4]:
        x.extend((hit[:,-n],match[:,-n]))
    return np.column_stack(x).astype('float32')


def forward(weights,which,x,flag):
    z=np.column_stack([x,np.full(len(x),flag)]).astype(float)
    for j in ('0','2','4'):
        z=z@weights[which+'_'+j+'.weight'].T+weights[which+'_'+j+'.bias']
        if j!='4':
            z=np.tanh(z)
    return 1/(1+np.exp(-z))


def check(seed,base,rows,metrics):
    train=data(base/f'train_{seed}.npz')
    d=data(base/f'events_{seed}.npz')
    w=data(base/f'weights_{seed}.npz')
    assert train['history'].shape==(65536,12)
    assert np.array_equal(train['action']==0,train['observed']==-1)
    h=d['history']
    y=d['phase']
    probe=d['sensor']
    assert h.shape==(16384,12)
    assert np.array_equal(y[::2],d['old']) and np.array_equal(y[1::2],d['new'])
    assert np.all(y[::2]!=y[1::2])
    equal=np.arange(12)<d['onset'][:,None]
    assert np.array_equal(h[::2][equal],h[1::2][equal])
    equal=np.arange(12)<=d['onset'][:,None]
    assert np.array_equal(h[::2][equal]%4,h[1::2][equal]%4)
    assert np.array_equal((probe[::2]-y[::2])%4,(probe[1::2]-y[1::2])%4)
    l,r=recommend(h),recommend(h[:,-3:])
    np.testing.assert_array_equal(l,d['long'])
    np.testing.assert_array_equal(r,d['recent'])
    x=embedding(h,l)
    alt=np.stack([forward(w,'agent',x,0),forward(w,'agent',x,1),forward(w,'ablated',x,0)],1)
    err=abs(alt-d['scores']).max()
    assert err<2.e-6
    buy=alt[...,1]-alt[...,0]>.15
    a=l==r
    v=buy[np.arange(len(y)),a.astype(int)]
    np.testing.assert_array_equal(buy[:,:2],d['checks'])
    chosen=w['rule_names'][w['rule_index'][a.astype(int)]]
    rule=(((h!=l[:,None]+4)&(np.arange(12)>=12-chosen[:,0,None])).sum(1)>=chosen[:,1])
    assert np.array_equal(w['rule_index'],w['calibration'].argmax(1))
    recovered=np.column_stack([v,np.zeros_like(a),np.ones_like(a),~a,buy[:,2],rule])
    np.testing.assert_array_equal(recovered,d['actions'])
    answers=np.where(recovered,probe[:,None],l[:,None])
    net=(answers==y[:,None])-.15*recovered
    for name,ix in [('agree',a),('all',np.ones_like(a)),('false_agree',a&(l!=y)),('true_agree',a&(l==y))]:
        record=metrics[seed,name]
        np.testing.assert_allclose(float(record['probe']),v[ix].mean(),atol=1.e-12)
        for i,k in enumerate(('agent','keep','buy','conflict','ablated','rule')):
            assert abs(float(record['net_'+k])-net[ix,i].mean())<1.e-12
    consensus=net[a].mean(0)
    budget=v[a].mean()
    same=(1-budget)*consensus[1]+budget*consensus[2]
    donor=probe.copy()
    donor[a&v]=np.roll(probe[a&v],1)
    shuffled=((np.where(v,donor,l)==y)-.15*v)[a].mean()
    gaps=[consensus[0]-baseline for baseline in (consensus[1],consensus[2],same,shuffled)]
    fa,ta=a&(l!=y),a&(l==y)
    h1,h0=v[fa].mean(),v[ta].mean()
    ok=min(fa.sum(),ta.sum())>=300 and h1>=.5 and h0<=.2 and h1-h0>=.3
    ok=ok and min(gaps[:3])>=.02 and gaps[3]>=.03
    assert int(rows[seed]['passed'])==int(ok)
    allgains=gaps+[(net[:,0]-net[:,j]).mean() for j in (4,5)]
    for val,key in zip(allgains,('keep','buy','random','permuted','ablated','rule')):
        assert abs(float(rows[seed]['gain_'+key])-val)<1.e-12
    return err,ok,allgains


def audit(base):
    with (base/'lines.csv').open() as f:
        rows={int(r['seed']):r for r in csv.DictReader(f)}
    with (base/'metrics.csv').open() as f:
        metrics={(int(r['seed']),r['stratum']):r for r in csv.DictReader(f)}
    blocks=[check(seed,base,rows,metrics) for seed in range(840301,840314)]
    error,passed,gain=zip(*blocks)
    low=np.mean(gain,axis=0)-2.178813*np.std(gain,axis=0,ddof=1)/np.sqrt(13)
    verdict=json.loads((base/'summary.json').read_text())
    assert verdict['passing']==sum(passed)
    assert verdict['primary']==(sum(passed)>=10 and (low[:4]>0).all())
    assert verdict['message_advantage']==(verdict['primary'] and (low[4:]>0).all())
    print('Independent NumPy verification of 212992 pre-check decisions and 425984 forced messages passed.')
    print('Maximum float64 vs saved probability discrepancy:',max(error))
    print('Rewards, agreement, rule choices, matched budget, verdict verified.')


if __name__=='__main__':
    if not __debug__:
        raise ValueError('Run without -O')
    audit(Path(sys.argv[1]))
