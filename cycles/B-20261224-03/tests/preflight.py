import numpy as np
from agency import world,explore,batch,Net,unpack,pack
from score import evaluate,policy
import time
def verify():
    rng=np.random.default_rng(8631)
    assert np.array_equal(policy(np.array([[0,1,1]])),[[0,.5,.5]])
    for task in ('K','D'):
        first,env,hidden=world(task,rng,256)
        M=hidden&1
        assert np.array_equal(env[0][0]!=env[0][1],M.astype(bool))
        a,y,e=first
        assert np.all(e==0) if task=='K' else np.all(abs(e)==1)
        draws=explore(rng,256)
        for blind in (False,True):
            net=Net(786,blind,'float64')
            obs,loss=batch(net,first,task,env=env,draws=draws)
            g={k:v.copy() for k,v in net.g.items()}
            x,o=unpack(pack(first,obs),task)
            assert all(np.array_equal(v,w) for v,w in zip(x+o,first+obs))
            assert loss==batch(net,x,task,obs=o)[1]
            assert all(np.array_equal(net.g[k],grad) for k,grad in g.items())
            assert set(o[0])=={0,1,2}
            if blind:
                q,h=net.first(*first)[:2]
                alt=(1-a,y,-e)
                q2,h2=net.first(*alt)[:2]
                assert np.array_equal(q,q2) and np.array_equal(h,h2)
                p,z,t,w=obs
                assert np.array_equal(net.last(h,p,z)[0],net.last(h,np.where(p==2,2,1-p),z)[0])
            errors=[]
            for k,v in net.p.items():
                dr=rng.normal(size=v.shape);dr/=np.linalg.norm(dr)
                initial=v.copy();eps=1e-5
                v[:]=initial+eps*dr
                plus=batch(net,x,task,obs=o)[1]
                v[:]=initial-eps*dr
                minus=batch(net,x,task,obs=o)[1]
                v[:]=initial
                errors.append(abs((plus-minus)/(2*eps)-(g[k]*dr).sum()))
            assert max(errors)<1e-7
            metrics,_=evaluate(net,task)
            print(task,'blind',blind,'replay, masks and oracle limits OK; max gradient error',max(errors))
    net=Net(781)
    t0=time.monotonic()
    for _ in range(20):
        batch(net,first,task,env=env,draws=draws);net.step()
    print('non-study benchmark, seconds/batch',(time.monotonic()-t0)/20)
if __name__=='__main__':verify()
