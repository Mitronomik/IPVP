"""Reconstruct B31 inputs from raw seed streams and check that classifiers never require outcomes at inference."""
import numpy as np
from pathlib import Path
import csv,io,zipfile
root=Path(__file__).resolve().parents[1]
with (root/'audit/cohort.csv').open() as f:
    rows=list(csv.DictReader(f))
for row in rows:
    seed=int(row['seed'])
    with zipfile.ZipFile(root/'artifacts'/f'errors_{seed}.zip') as z:
        def get(k): return np.load(io.BytesIO(z.read('exam_'+k+'.npy')),allow_pickle=False)
        d={k:get(k) for k in ('rep','mode','old','rotation','condition','group','w','v','b','c','rates','initial')}
    for j in range(50):
        mode='LPXTS'[d['mode'][j]]
        key=np.random.SeedSequence([seed,int(d['rep'][j]),0,31])
        world,other=map(np.random.default_rng,key.spawn(2))
        n=4608
        idx=world.integers(3,size=n)
        u=world.uniform(.50,.90,(n,1))
        moving=u*[-1,1]+world.uniform(-.04,.04,(n,2))
        still=u*world.choice([-1,1],(n,1))+world.uniform(-.04,.04,(n,2))
        ref=world.uniform(.50,.90,(n,1))*[-1,1]+world.uniform(-.04,.04,(n,2))
        world.choice([-1,1],(n,1))
        gain=world.uniform(.75,1.25,(n,1))
        shift=world.uniform(-.25,.25,(n,1))
        sign=world.choice([-1,1],n)
        level=np.where((idx==1)[:,None],still,moving*(idx-1)[:,None])
        old_x=shift+gain*sign[:,None]*np.column_stack([level,ref])
        h=other.integers(2,size=n,dtype=np.int8)
        other.choice([-1,1])
        other.random(n)
        x=other.normal(size=(n,6))
        if mode in 'LT': x[:,0]=np.where(h==1,abs(x[:,0]),-abs(x[:,0]))
        if mode=='P': x[:,0]=np.where(h==1,abs(x[:,0]),-abs(x[:,0]))*np.sign(x[:,1])
        rot=d['rotation'][j]
        context=x@rot
        np.testing.assert_allclose(rot@rot.T,np.eye(6),atol=2e-14)
        if mode=='L': np.testing.assert_array_equal(context@rot[0]>0,d['condition'][j])
        if mode=='P': np.testing.assert_array_equal((context@rot[0])*(context@rot[1])>0,d['condition'][j])
        # Do not use any outcome bits, actual target or latent condition to read the fitted categories.
        inputs=np.column_stack([old_x,np.eye(3)[d['old'][j]],context])
        z=inputs@d['w'][j]+d['b'][j]
        predicted=(z**2@d['v'][j]+d['c'][j]).argmax(1)
        np.testing.assert_array_equal(predicted,d['group'][j])
    print(seed,50*n,'category assignments checked')
