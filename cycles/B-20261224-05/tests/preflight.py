from learn import *
from copy import deepcopy
def check():
    rng=np.random.default_rng(5912)
    w,u=sample_world(rng,256)
    t,z,s,g,a,h=decode_world(w)
    price=np.where(h,HIGH,LOW)
    assert set(s)=={0,1,2}
    world=(t,z,s,g,a,u)
    agent=Net(1909,'float64')
    log,loss,adv=train_batch(agent,price,world=world)
    aa,read,initial,bit,decision,win=unpack(log)
    assert np.array_equal(log,pack(*unpack(log)))
    assert np.array_equal(read,(aa==s)*(aa>0)*a)
    assert np.array_equal(initial,g) and np.array_equal(win,decision==t)
    assert np.array_equal(bit,t*((g+read.sum(0))>0))
    assert np.max(abs(adv.sum(1)))<1e-10
    first={k:v.copy() for k,v in agent.g.items()}
    new=train_batch(agent,price,tape=log)[1]
    assert new==loss and all(np.array_equal(v,agent.g[k]) for k,v in first.items())
    # If both instruments are silent and there is no free clue, goals cannot change actions.
    a0=a*0
    logs=[unpack(train_batch(agent,price,world=(v,z,s,g*0,a0,u))[0]) for v in [t,1-t]]
    for k in range(5):assert np.array_equal(logs[0][k],logs[1][k])
    errs=[]
    for observer in [False,True]:
        _,_,adv=train_batch(agent,price,tape=log,observer=observer)
        grad={k:v.copy() for k,v in agent.g.items()}
        for k,v in agent.p.items():
            step=rng.normal(size=v.shape);step/=np.linalg.norm(step)
            orig=v.copy();eps=1e-5
            def objective(scale):
                v[:]=orig+scale*step
                return train_batch(agent,price,tape=log,observer=observer,fixed_adv=adv)[1]
            d=(objective(eps)-objective(-eps))/(2*eps)
            v[:]=orig
            errs.append(abs(d-(step*grad[k]).sum()))
    assert max(errs)<1e-7
    print('Gradients, encoding and non-leakage OK. Max directional error',max(errs))
    start=time.monotonic()
    net=Net(8711);copy=deepcopy(net)
    for j in range(20):
        w,u=sample_world(rng)
        t,z,s,g,a,h=decode_world(w)
        price=np.where(h,HIGH,LOW)
        log=train_batch(net,price,world=(t,z,s,g,a,u))[0]
        train_batch(copy,price,tape=log)
        net.step();copy.step()
    assert all(v.tobytes()==copy.p[k].tobytes() for k,v in net.p.items())
    print('Bitwise replay OK, seconds per batch and replay',(time.monotonic()-start)/20)
if __name__=='__main__':check()
