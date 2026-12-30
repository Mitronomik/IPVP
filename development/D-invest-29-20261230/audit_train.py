"""Reconstruct selected payouts using a separate assignment algorithm."""
from train import *
def payments(d,reg):
    paid=reg[:,:,None].astype('i2')
    total=np.zeros_like(reg,'i2');count=np.zeros_like(reg,'i1')
    signal=np.zeros((*reg.shape,2),'i1')
    for j in range(3):
        choice=(count<2)&(d['plus'][:,:,j]==1)
        path=paid+(1-paid)*d['draws'][:,:,j,:]
        total+=choice*path.sum(-1)
        for k in (0,1):
            signal[:,:,k]+=((count==k)&choice)*path[:,:,0]
        count+=choice
    return 2*total-3,signal
def verify(s):
    logs=[read(a+str(s))['log'] for a in ARMS]
    r=rng(s,11)
    assert all(np.array_equal(logs[0][...,1],u[...,1]) for u in logs)
    for i in range(64):
        data=sample(r,128,64)
        base=np.repeat(data['stable'][:,None],64,axis=1)
        change=base.copy()
        for t in range(1,64):change[:,t]=change[:,t-1]^(data['coin'][:,t-1]<.06)
        for indices,env in [([0,1],change),([2],base)]:
            cash,pairs=payments(data,env)
            for k in indices:
                u=logs[k][i].transpose(1,0,2);m=u[...,0]
                assert np.array_equal(u[...,2],m*cash)
                assert np.array_equal(u[...,3:],m[...,None]*pairs)
    print(s,len(ARMS)*64*128*64,'decisions verified',flush=True)
if __name__=='__main__':
    for s in SEEDS:verify(s)
