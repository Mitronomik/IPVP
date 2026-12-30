from world import *
import sys
def train(s,replay=False):
    w=init(s);m=[a*0 for a in w];v=[a*0 for a in w]
    r=rng(s,11);e=rng(s,12);n=128;logs=[];path=[pack(w)];trace=[]
    if replay:stored=read(f'weights{s}')
    for g in range(100):
        if not replay:rho=r.choice([0,2],n).astype('i1')
        mem=np.zeros((n,8),dtype='i1')
        if replay and g%20==0:record=read(f'paid{s}_{g//20}')['log']
        for t in range(24):
            step0=24*g+t
            if replay:
                data=record[g%20,t]
                assert np.array_equal(data[:,:8],mem)
                h,c=data[:,8],data[:,9]
            else:h,c=train_offers(r,n)
            x=features(mem,h,c)
            choice=forward(w,x)[0].argmax(1)
            random=e.random(n)<.65-.55*step0/2399
            k=np.where(random,e.integers(9,size=n),choice)
            if replay:
                assert np.array_equal(k,data[:,10]) and np.array_equal(random,data[:,11])
                rew,first=data[:,12],data[:,13:15]
            else:
                base,u=tape(r,n)
                rew,first=pay(base,paths(base,u,rho),h,c,k)
                logs.append(np.column_stack([mem,h,c,k,random,rew,first]).astype('i2'))
            loss=step(w,m,v,step0+1,x,k,rew)
            trace.append([loss,k.mean(),rew.mean()/8,random.mean()])
            memory(mem,first)
        path.append(pack(w))
        if replay:assert stored['path'][g+1].tobytes()==path[-1].tobytes()
        elif g%20==19:
            save(f'paid{s}_{g//20}',log=np.array(logs).reshape(20,24,n,15));logs=[]
    assert np.isfinite(trace).all() and np.isfinite(path).all()
    if replay:assert np.array(trace).tobytes()==stored['trace'].tobytes()
    else:
        save(f'weights{s}',path=np.array(path),trace=np.array(trace))
        save(f'cal{s}',**calibration(s))
    print(s,'replay identical' if replay else 'trained',len(trace),len(trace)*n,flush=True)
if __name__=='__main__':
    for s in SEEDS:train(s,'replay' in sys.argv)
