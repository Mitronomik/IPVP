"""Recreate the physical signs and costs independently of pay(), then verify the public ledger."""
from world import *
def verify(s):
    tape_rng=rng(s,11);count=0;selected=0
    for part in range(5):
        log=read(f'paid{s}_{part}')['log']
        for group in log:
            rho=tape_rng.choice([0,2],128)
            hist=np.zeros((128,8),dtype='i2')
            for d in group:
                h=tape_rng.choice([1,4,8],128);c=tape_rng.choice([1,4,8],128)
                assert np.array_equal(d[:,:8],hist)
                assert np.array_equal(d[:,8],h) and np.array_equal(d[:,9],c)
                k=d[:,10]
                first=tape_rng.integers(0,2,(128,8),dtype='i1')
                coin=tape_rng.integers(0,4,(128,8,8),dtype='i1')
                taken=first*(np.arange(8)<k[:,None])
                keep=(taken==1)&(taken.cumsum(1)<=2)
                flipped=(coin<(2-rho[:,None,None])).cumsum(2)%2
                later=1-2*flipped
                cash=(later*keep[...,None]*(np.arange(8)<h[:,None,None])).sum((1,2))
                assert np.array_equal(d[:,12],cash*8-c*k)
                for j in (1,2):
                    signal=(later[:,:,0]*(keep&(keep.cumsum(1)==j))).sum(1)
                    assert np.array_equal(d[:,12+j],signal)
                    hist=np.where(signal[:,None]!=0,np.column_stack([hist[:,1:],signal]),hist)
                count+=len(k);selected+=k.sum()
    print(s,count,selected,'verified training choices and disclosed results')
if __name__=='__main__':
    for s in SEEDS:verify(s)
