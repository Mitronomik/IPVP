"""Reconstruct prior failures from encoded traces without stepping a network."""
from common import *
def key(r):
    return int(r['block']),r['arm'],int(r['stage']),r['mode'],int(r['seed'])
counts={(*key(r),int(r['excluded'])):tuple(int(r[k]) for k in ('total','paid','direct','repeat')) for r in rows('evidence')}
table={key(r):r for r in rows('matched')}
stored=read('matched')['actions']
n=0
for l,b in enumerate(BLOCKS):
    t=read(f'tape{b}')
    p,m,y,a,live=prev.environment(t,'Main')
    ev=np.where((m==1)&(a[...,None]==0),np.array([-.1,-.1,-.1,0]),y/10.)
    data=read(f'Main{b}')
    for i,arm in enumerate(ARMS):
        for j,stage in enumerate(STAGES):
            for k,mode in enumerate(MODES[:3]):
                for u,seed in enumerate(SEEDS):
                    z=data['selected'][i,j,k,u]
                    keys=(b,arm,stage,mode,seed)
                    bits=np.where((z>=8)&(z%4<3),1<<(z%4),0)
                    known=np.bitwise_or.accumulate(bits[36:-1,:,1:],axis=0)[-16:]
                    bad=np.array([0,1,1,2,1,2,2,3])[known]
                    assert bad.max()<=2
                    end=z[-16:,:,1:]%4
                    target=live[-16:,:,1:]
                    assert ((known & (1<<target))==0).all()
                    for q in range(3):
                        sel=bad==q
                        assert counts[(*keys,q)]==(sel.sum(),(end[sel]<3).sum(),(end[sel]==target[sel]).sum(),((known[sel]&(1<<end[sel]))!=0).sum())
                    act=stored[l,i,j,u] if k==1 else data['alt'][3+int(k==2)]
                    buy=z%4<3
                    assert np.array_equal(buy,act<3)
                    take=lambda r:np.take_along_axis(r,act[...,None],-1)[...,0]
                    failure=buy&(take(y)<0)
                    assert np.array_equal((failure.cumsum(0)-failure)[buy]%3,act[buy])
                    r=table[keys]
                    val=take(ev)
                    pred=np.mean([val[tt:,:,1:,ix].mean() for ix,tt in enumerate(t['tau'])])
                    assert abs(pred-float(r['expected']))<1e-10
                    assert int(r['correct_count'])==(act[-16:,:,1:]==target).sum()
                    n+=1
assert n==len(table)==len(counts)//3
print(n,'route/budget/reward profiles and',3*n,'prior evidence groups verified')
