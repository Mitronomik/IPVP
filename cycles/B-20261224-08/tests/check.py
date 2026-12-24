from world import *
import copy
def check():
    rng=np.random.default_rng(814513)
    net=State(100,'float64');router=Router(101,'float64')
    seq,laws=history(rng,31,24)
    assert np.array_equal(seq,unpack(pack(seq),seq.shape))
    assert not np.isin(laws,UNSEEN).any()
    assert set(TRAIN)|set(UNSEEN)==set(range(16))
    assert len(set(map(tuple,observe(np.arange(16),float))))==16
    for law in range(16):
        for slot in range(8):
            assert response(law,slot)==((slot%2+int(f'{law:04b}'[::-1][slot//2]))%2)
            assert response(law,slot)+response(law,slot^1)==1
    errs=[]
    for obj,args in [(net,(seq,)),(router,(rng.random((64,2)),rng.normal(size=64)))]:
        obj.loss(*args);grad=copy.deepcopy(obj.g)
        for _ in range(12):
            dx={k:rng.normal(size=v.shape) for k,v in obj.p.items()}
            def calc(step):
                other=copy.deepcopy(obj)
                for k,v in dx.items():other.p[k]+=step*v
                return other.loss(*args)
            errs.append(abs((calc(1.e-6)-calc(-1.e-6))/2.e-6-sum((grad[k]*v).sum() for k,v in dx.items())))
    assert max(errs)<1e-7
    print('24 directional derivatives max error',max(errs))
    e=worlds(102);sim=simulate(net,router,e)
    assert np.array_equal(np.bincount(e['law'])[UNSEEN],np.full(4,64))
    a=e['available'];hold=a^1
    assert (a//2==np.arange(4)).all()
    assert np.all(sim['change']['observed'][0]!=sim['stable']['observed'][0])
    for key in ARMS:
        v=sim[key]['observed'];act=sim[key]['actions']
        assert np.all((v[1:]==255)==(act==0))
        assert not np.any((v[:,:,None]%8==hold[None])&(v[:,:,None]!=255))
    # A toy probe sequence measuring each type once suffices, copying its value fails.
    z=response(e['law'][:,None],a)
    true=response(e['law'][:,None],hold)
    assert np.all(true==1-z) and (z==true).mean()==0
    assert np.all(response(15,a)==1-a%2)
    print('16 rules, disjoint training rules, equal pairs, unseen features, transfer oracle and visible replay passed')
if __name__=='__main__':check()
