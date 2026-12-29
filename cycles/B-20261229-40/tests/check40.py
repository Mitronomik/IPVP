"""Audit the recorded data without calling the world or training routines."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run40 import ROOT,read,COHORT,SCENES,ARMS,T,N,W,hashlib
import agent40

def check(row):
    seed=int(row['seed'])
    g=int(row['g'])
    h,d=read(ROOT/f'artifacts/memory_{seed}.zip')
    assert h['row']==row and h['scenes']==SCENES and h['arms']==ARMS
    net={k:d[k] for k in ('u','b','v','d')}
    a,b,c=d['abc'].T
    s,r=d['s'],d['r']
    assert np.all((s>=3)&(s<=8)&(r-s>=21)&(r-s<=29))
    assert np.all((a!=b)&(a!=c)&(b!=c))
    j=np.arange(T)
    logs=np.stack([d['log_'+k.lower()] for k in SCENES])
    ac,y=logs%16,logs//16
    assert ac.shape==(5,9,N,T) and ac.max()<g and y.max()<=1
    assert np.all((logs==logs[:1])|(j>=s[:,None]))
    assert np.all((ac==ac[:1])|(j>s[:,None]))
    assert np.all((logs[:3]==logs[:1])|(j>=r[:,None]))
    assert np.all((ac[:3]==ac[:1])|(j>r[:,None]))
    assert np.all((logs[:,5:7]==logs[:,:1])|(j>=r[:,None]))
    for k,last in enumerate([a,b,c,a,a]):
        target=np.where(j<r[:,None],np.where(j<s[:,None],a[:,None],b[:,None]),last[:,None])
        if k>=3:
            target=np.where((k==4)&(j>=s[:,None])&(j<s[:,None]+2),-1,a[:,None])
        assert np.array_equal(target,d['loc'][k])
        z=d['tape'][np.arange(N)[:,None],j,ac[k]]
        assert np.array_equal(y[k],(z==2)|((z==1)&(ac[k]==target)))
        acts=np.column_stack([d['warm_act'],ac[k,0]])
        bits=np.column_stack([d['warm_y'],y[k,0]])
        for t in range(T):
            sl=slice(W+t-12,W+t)
            f,q,_=agent40.predict(net,acts[:,sl],bits[:,sl],d['memory'])
            assert np.array_equal(ac[k,0,:,t],(f+5*q*d['memory']).argmax(1))
            assert np.array_equal(q[np.arange(N),a].astype('float32'),d['gate_'+SCENES[k].lower()][:,t])
    return f'{seed} ok'

if __name__=='__main__':
    for row in COHORT:
        print(check(row))
