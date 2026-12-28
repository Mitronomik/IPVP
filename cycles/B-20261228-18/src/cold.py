"""Fresh-world split policy, without logs. Compare recorded responses, ignored responses and replay."""
from split import *
def path3(i):return ROOT/f"artifacts/cold_{POOL[i]['seed']}.zip"
def cold_run(i,mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file=path3(i)
    if mode=='fit':assert not file.exists()
    info=POOL[i];g=info['seed']
    _,prior=read(path2(i));par=prior['policy']
    w,_=test_worlds(g+800000);rank=w['rank'];events=w['change'][[0,5]]
    # No record from w['history'] is used here.
    hitcount=np.zeros((2,2,N,K),float);a=np.zeros_like(hitcount)
    ticks=np.zeros_like(hitcount)
    gap=0;budget=24
    actions=np.full((2,2,N,T),K,'u1')
    stale=np.zeros_like(ticks,bool)
    losses=np.zeros_like(actions)
    found=np.zeros_like(actions)
    for t in range(T):
        a+=1;gap+=1
        stale |= events[:,None,:,t,:]
        x=np.array([np.log1p(gap),np.log(max(1,budget)/(T-t)),0.])
        if budget and neural(par[None,:WIDTH],x.reshape(1,1,3))[0,0]>0:
            feat=np.stack([np.log1p(a),np.log1p(80*hitcount/np.maximum(1,ticks)),np.zeros_like(a)],-1)
            q=neural(par[None,WIDTH:],feat.reshape(1,-1,3)).reshape(a.shape)
            chosen=q.argmax(3)
            key=chosen[:,:,:,None]==np.arange(4)
            measured=key&stale
            hitcount[:,0]+=measured[:,0]
            ticks+=key*a
            stale[key]=False
            a[key]=0
            actions[:,:,:,t]=chosen
            found[:,:,:,t]=measured.any(3)
            gap=0;budget-=1
        losses[:,:,:,t]=stale.sum(3)
    assert np.array_equal(actions[0,:,:,:48],actions[1,:,:,:48])
    assert np.array_equal(actions[0,1],actions[1,1])
    assert np.all((actions<K)==(actions[0,0,0]<K))
    for j in (0,1):assert np.array_equal(actions[j,0,:,np.argmax(actions[j,0,0]<K)],actions[j,1,:,np.argmax(actions[j,1,0]<K)])
    perm=np.array([list(x)+[4] for x in itertools.permutations(range(4))],dtype='u1')
    shifted=perm[:,actions[:,0]]
    dirty=np.zeros((24,2,N,K),bool)
    replay=np.zeros_like(shifted)
    for t in range(T):
        dirty|=events[None,:,:,t,:]
        dirty&=shifted[:,:,:,t,None]!=np.arange(K)
        replay[:,:,:,t]=dirty.sum(3)
    assert np.array_equal(replay[0],losses[:,0])
    arrays=dict(rank=rank,events=events,policy=par,actions=actions,found=found,losses=losses,
                permutations=perm,replay=replay)
    meta=dict(**info,exam=g+800011,limit=24,tests=['stable','switch'],controllers=['live','ignore'],
              parent_sha256=hashlib.sha256(path2(i).read_bytes()).hexdigest())
    if mode=='fit':save(file,meta,arrays)
    m,y=read(file);assert m==meta;same(arrays,y)
    print(i,g,mode,'OK',meta['parent_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':cold_run(int(sys.argv[1]),sys.argv[2])
