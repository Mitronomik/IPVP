"""Exploratory only. Frozen after the primary result in AFTER.md."""
from audit import gru
from analyze import get,grouped
from exam import *
def main():
    check('LOCK.sha256')
    W=[read('fit'+str(i))['path'][-1] for i in SEEDS]
    details=[];mx=0
    for b in BLOCKS:
        arch=read(str(b));record={}
        for panel,(lens,n,k) in PANEL.items():
            for L in lens:
                z=get(arch,panel,L);x=features(z)
                j=z['first'][1]-1;ids=np.arange(n)
                assert np.all(j>=0)
                outcomes=[]
                for mag in (.05,1.):
                    y=x.copy();y[:,ids,j,0]=mag/4
                    assert np.array_equal(y[...,0]>0,x[...,0]>0)
                    batch=y.reshape(-1,L,4)
                    q=[]
                    for w in W:
                        p=forward(unpack(w),batch)[0]*4
                        alt=gru(w,batch)*4
                        mx=max(mx,abs(p-alt).max())
                        assert mx<1e-10 and np.array_equal(p.argmax(-1),alt.argmax(-1))
                        q.append(p.reshape(2,n,2))
                    outcomes.append(q)
                name=panel+str(L)
                record[name]=np.array(outcomes)
                a=record[name].argmax(-1)
                for i,s in enumerate(SEEDS):
                    u,v=a[:,i]
                    details.append(dict(block=b,panel=panel,length=L,seed=s,n=n,
                        weak_pair=(u[0]>u[1]).mean(),strong_pair=(v[0]>v[1]).mean(),
                        weak_closed=u[0].mean(),strong_closed=v[0].mean(),weak_temporary=u[1].mean(),strong_temporary=v[1].mean(),
                        stop_temp=(u[1]>v[1]).mean(),start_temp=(u[1]<v[1]).mean(),
                        stop_closed=(u[0]>v[0]).mean(),start_closed=(u[0]<v[0]).mean()))
        save('probe'+str(b),**record)
    write('sensitivity',details);write('probe_summary',grouped(details,['panel']))
    write('probe_lengths',grouped(details,['panel','length']))
    print('OK',sum(r['n'] for r in details),'pair-seed comparisons, no ordinary openings changed. max numeric error',mx)
if __name__=='__main__':main()
