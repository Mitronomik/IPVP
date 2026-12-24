"""One common past, indistinguishable first conflicts, then freely selected instruments."""
from learner import *
W=256
T=12
ARMS=['change','fault','stable','blind','random','balanced','uncertain','replay_old']
def worlds(seed):
    rng=np.random.default_rng(seed+21)
    law=rng.permutation(np.repeat(UNSEEN,W//4))
    q=np.tile(np.repeat(np.arange(8),3),(W,1))
    q=np.take_along_axis(q,rng.random(q.shape).argsort(1),axis=1).T
    past=(q+8*response(15,q))
    available=2*np.arange(4)+rng.integers(2,size=(W,4))
    # All four target instances are sealed. The first object has an available feature.
    changed=response(law[:,None],available)!=response(15,available)
    alarm=np.where(changed,rng.random((W,4)),2).argmin(1)
    rank=rng.random((T,W,4)).argsort(2)
    return {k:v.astype('uint8') for k,v in dict(law=law,past=past,available=available,alarm=alarm,rank=rank).items()}

def choose(mem,router,h,available,rank,method,counts,enabled):
    # Scoring cannot see a future reading, hidden law or test accuracy.
    p=mem.predict(h)
    x=np.stack([np.take_along_axis(p,available,axis=1),np.take_along_axis(p,available^1,axis=1)],2)
    if method=='random':scores=np.ones_like(x[:,:,0])
    elif method=='balanced':scores=(T+1-counts).astype('float32')
    elif method=='uncertain':scores=x[:,:,0]*(1-x[:,:,0])
    else:scores=router.score(x)
    best=scores.max(axis=1)
    move=np.where(scores==best[:,None],rank,10).argmin(1)
    return np.where((best>0)&enabled,move,-1),scores

def rollout(mem,router,start,e,arm,budget=None,forced=None):
    n=len(start);ii=np.arange(n);available=e['available']
    h=start.copy()
    initial_law=e['law'] if arm not in ('stable','blind') else 15
    next_law=15 if arm in ('stable','fault','replay_old') else e['law']
    q=available[ii,e['alarm']]
    first=(q+8*response(initial_law,q)).astype('uint8')
    h=mem.update(h,first)
    states=[start,h.copy()]
    inputs=[first]
    scores=[];moves=[];cnt=np.zeros((n,4),int)
    for t in range(T):
        enabled=np.ones(n,bool) if budget is None else t<budget
        a,s=choose(mem,router,h,available,e['rank'][t],arm,cnt,enabled)
        if forced is not None:a=forced[t].astype(int)-1
        rows=ii[a>=0];kind=a[rows]
        which=available[rows,kind]
        val=response(np.broadcast_to(next_law,(n,))[rows],which)
        obs=np.full(n,255,'uint8')
        obs[rows]=which+8*val
        h[rows]=mem.update(h[rows],obs[rows])
        cnt[rows,kind]+=1
        states.append(h.copy());inputs.append(obs);scores.append(s);moves.append((a+1).astype('uint8'))
    states=np.stack(states)
    return dict(observed=np.stack(inputs),actions=np.stack(moves),counts=cnt.astype('uint8'),
                scores=np.stack(scores),states=states,pred=mem.predict(states))

def replay(mem,past,observed):
    h=mem.gru(observe(past,mem.dtype))[0]
    for v in observed:
        mask=v!=255
        h[mask]=mem.update(h[mask],v[mask])
    return h

def simulate(mem,router,e):
    hidden=mem.gru(observe(e['past'],mem.dtype))[0]
    out={}
    for arm in ARMS:
        b=out['change']['counts'].sum(1) if arm in ('random','balanced','uncertain') else None
        fixed=out['change']['actions'] if arm=='replay_old' else None
        out[arm]=rollout(mem,router,hidden,e,arm,b,fixed)
    for u,v in [('change','fault'),('stable','blind')]:
        assert np.array_equal(out[u]['states'][:2],out[v]['states'][:2])
        assert np.array_equal(out[u]['actions'][0],out[v]['actions'][0])
        same=np.logical_and.accumulate(out[u]['observed']==out[v]['observed'],axis=0)
        assert np.array_equal(out[u]['actions'][same[:-1]],out[v]['actions'][same[:-1]])
        assert np.array_equal(out[u]['states'][1:][same],out[v]['states'][1:][same])
    assert np.array_equal(replay(mem,e['past'],out['change']['observed']),out['change']['states'][-1])
    return out

def run(i,dest):
    assert i in range(16)
    seed=8100000+i*101
    path=dest/f'test_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    start=time.monotonic()
    mem,router=restore(dest/f'train_{seed}.zip',seed)
    e=worlds(seed);out=simulate(mem,router,e)
    data={'world/'+k:v for k,v in e.items()}
    for arm,obj in out.items():
        for k,v in obj.items():
            assert np.isfinite(v).all()
            # Alternative schedules store just the two boundary states and final predictions.
            if arm not in ('change','fault','stable','blind') and k in ('states','pred'):v=v[[0,-1]]
            data[arm+'/'+k]=v
    data['external_reward']=np.zeros((W,T+1),'uint8')
    save(path,dict(index=i,seed=seed,world=seed+21,arms=ARMS,slots=T,families=W,
        runtime=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
