"""Reevaluate the previous frozen weights on the new, paired panel."""
from analyze import get, OUT, score, before, latency
from experiment import *
import csv

def compare():
    data=get('worlds')
    rows=[]
    samples=rng(92001).integers(0,N//2,size=(5000,N//2))
    def diff(a):
        means=a.reshape(-1,2).mean(1)[samples].mean(1)
        return a.mean(),*np.quantile(means,[.05,.95])
    for rep in [1,2,3]:
        with np.load(ROOT.parent / 'raw'/f'net{rep}.npz',allow_pickle=False) as z:
            w=[z[k] for k in 'abcd']
        for world in WORLDS:
            x=data[world]
            p=play(x,data['y'],w)
            old=p.argmax(2).astype('u1')
            pairs,code=np.unique(p.reshape(-1,2),axis=0,return_inverse=True)
            assert np.array_equal(pairs[code.reshape(N,T)],p) and np.isfinite(p).all()
            save('ref_'+world+str(rep),prob=pairs,code=code.reshape(N,T).astype('u4'),net=old,
                 yoked=old[np.arange(N)^1])
            new=get(world+str(rep))['net']
            def acc(arm):
                votes=np.where(arm[:,:,None]==0,x[:,16:,1:3],x[:,16:,3:])
                return ((votes.sum(-1)+x[:,16:,0]>=2)==data['y'][:,16:]).mean(1)
            def lag(arm):
                l=latency(arm,data['u'],data['v'])
                return np.median(l[l<T]) if (l<T).any() else 'NA'
            d,lo,hi=diff(acc(new)-acc(old))
            rows.append(dict(rep=rep,world=world,ref_acc=acc(old).mean(),rare_acc=acc(new).mean(),
                  delta=d,lower95=lo,upper95=hi,ref_B=old.mean(),rare_B=new.mean(),ref_lag=lag(old),
                  rare_lag=lag(new),passed=lo>0 if world=='stable' else lo>-.005 if world=='swap' else 'NA'))
    with (OUT/'paired.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    compare()
