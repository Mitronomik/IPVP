from split import *
from itertools import product
from copy import deepcopy

def test():
    # Exhaust every initial observation, possible action and two predictions.
    rows=np.array(list(product(range(8),range(3))))
    w=(rows[:,0]+8*rows[:,1]).astype('uint8')
    b,lock,rate,x=decode(w,'cold',1)
    assert not lock.any()
    for a in range(4):
        for l,r in product(range(2),repeat=2):
            gross=outcome(b,np.tile([l,r],(len(b),1)),lock)
            assert np.all(gross==.75)
            assert np.allclose(gross-rate*(a>0),.71 if a else .75)
    for hidden in (1,2):
        part=rows[:,1]==hidden
        best=[]
        for a in range(4):
            groups={}
            for s,t in zip(x[part],b[part]):
                groups.setdefault(tuple(s)+(t[a-1] if a else -1,),[]).append(t[:2])
            best.append(sum(np.maximum(np.sum(h,0),len(h)-np.sum(h,0)).sum() for h in groups.values())/16-.04*(a>0))
        assert np.allclose(best,[.75]+[.96 if a==hidden else .71 for a in range(1,4)])
        print('open oracle skip,L,R,noise',hidden,best)
    print('locked oracle skip,L,R,noise',.75,.71,.71,.71)
    rng=np.random.default_rng(620712)
    w,u=worlds(rng)
    errs=[]
    for role in ROLES+("neutral",):
        for j in ([1300] if role=="neutral" else [1,1300] if role=="switch" else [1]):
            bits,paid,rate,x=decode(w,role,j)
            changed=w.copy()
            for k in [1,2]:changed[((w>>3)&3)==k]^=k
            changed^=4
            assert np.array_equal(x,decode(changed,role,j)[-1])
            net=make(47,'float64')
            rec,loss,adv=batch(net,x,paid,rate,env=(bits,u))
            a,val,ans,gross=unpack(rec)
            assert np.array_equal(rec,pack(a,val,ans,gross))
            assert not adv[1][~paid].any()
            if role=='ledger':assert not adv[0][~paid].any()
            grad=deepcopy(net.g)
            assert batch(net,x,paid,rate,tape=rec)[1]==loss and all(np.array_equal(grad[k],net.g[k]) for k in grad)
            for _ in range(5):
                v={k:rng.normal(size=q.shape) for k,q in grad.items()}
                h=1e-6
                def shifted(s):
                    other=deepcopy(net)
                    for k,d in v.items():other.p[k]+=s*h*d
                    return batch(other,x,paid,rate,tape=rec,adv=adv)[1]
                err=abs((shifted(1)-shifted(-1))/(2*h)-sum((grad[k]*v[k]).sum() for k in grad))
                errs.append(err)
    assert max(errs)<1e-7
    print('30 directional derivatives, largest error',max(errs))
    print('sealed predictions, nuisance/target masking, paired draws, replay and ledger passed')
if __name__=='__main__':test()
if __name__=='__main__':
    q=make(3)
    x=np.array([[0,1,-1],[0,-1,-1],[1,0,-1],[1,1,-1]],dtype='float32')
    l,_,_=policy(q,x)
    assert np.allclose(l[0],l[1]) and np.allclose(l[0],l[2,[0,2,1,3]])
    assert l[3,1]==l[3,2]
    w,u=worlds(np.random.default_rng(42))
    a=decode(w,'switch',1201);b=decode(w,'neutral',1201)
    v=batch(q,a[3],a[1],a[2],env=(a[0],u))[0]
    v2,_,adv=batch(q,b[3],b[1],b[2],env=(b[0],u))
    assert np.array_equal(v,v2) and not np.any(adv) and not any(g.any() for g in q.g.values())
    print('Symmetry, identical first choices and zero neutral gradients passed')
