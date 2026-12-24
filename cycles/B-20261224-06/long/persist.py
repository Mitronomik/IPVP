"""Reopen the optimizer at the fork, replay 600, then run 4200 new closed batches."""
from pathlib import Path
import sys,zipfile,io,json,time
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'separated'/'src'))
from split import *
from measure import read,load,testnet,write
SHOTS=(600,900,1200,1800,2400,3600,4800)

def begin(seed):
    with zipfile.ZipFile(here.parent/'separated'/'artifacts'/f'split_{seed}.zip') as z:
        net=load(z,'switch',1200)
        net.i=1200
        for field in ('m','s'):
            for k in net.p:getattr(net,field)[k]=read(z,'fork/'+field+'/'+k)
        for w,v in zip(read(z,'world')[1200:],read(z,'switch/log')[1200:]):
            truth,paid,rate,x=decode(w,'switch',1300)
            batch(net,x,paid,rate,tape=v)
            net.step()
        for k,v in net.p.items():assert np.array_equal(v,read(z,'switch/1800/'+k))
        return net

def replace_reading(net,seed):
    rng=np.random.default_rng(seed+43)
    w,u=worlds(rng)
    bits,paid,rate,x=decode(w,'switch',1801)
    v=batch(net,x,paid,rate,env=(bits,u))[0]
    grad=copy.deepcopy(net.g)
    a,val,ans,gross=unpack(v)
    # Independent readings on either beacon, the same choices and prediction draws.
    noise=bits.copy()
    noise[:,:2]=rng.integers(2,size=(N,2))
    t=batch(net,x,paid,rate,env=(noise,u))[0]
    b,new,second,g=unpack(t)
    assert np.array_equal(a,b) and np.array_equal(gross,g)
    assert np.any(new!=val) and np.any(ans!=second)
    assert all(np.array_equal(grad[k],net.g[k]) for k in grad)
    return dict(control_world=w,control_v=v,control_t=t,control_noise=noise)

def run(i,dest):
    assert i in range(16)
    seed=6200000+101*i
    path=dest/f'long_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    net=begin(seed)
    data=replace_reading(net,seed)
    data.update(world=np.empty((4200,N),'uint8'),log=np.empty((4200,N),'uint8'))
    rng=np.random.default_rng(seed+33)
    base.snapshot(data,net,'switch',600)
    for j in range(601,4801):
        w,u=worlds(rng)
        bits,paid,rate,x=decode(w,'switch',1200+j)
        assert not paid.any() and (rate==COST).all()
        v,loss,_=batch(net,x,paid,rate,env=(bits,u))
        assert np.isfinite(loss)
        net.step()
        data['world'][j-601]=w;data['log'][j-601]=v
        if j in SHOTS:base.snapshot(data,net,'switch',j)
    save(path,dict(index=i,seed=seed,env_seed=seed+33,control_seed=seed+43,shots=SHOTS,
         batch=N,extra=4200,seconds=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
