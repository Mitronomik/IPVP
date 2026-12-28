"""Secondary study 17R. Restore pre-recovery states, extend the identical trajectories."""
from experiment import *
L=768
def extension(g,r,parent,target,sign):
    rng=np.random.default_rng(g+500+r)
    shape=(L-192,B)
    x=rng.uniform(-2,2,shape)
    b=rng.integers(2,size=shape)
    d=b^(rng.random(shape)<.1)
    base=(x+rng.normal(0,1.5,shape))[:,:,None]+rng.normal(0,.20,shape+(2,))
    z=rng.integers(2,size=(shape[0],4,B))
    z[:,target-3]=b
    active=(2*z-1)*sign[None,:,None]+rng.normal(0,.35,z.shape)
    previous=expit(forward(parent[0],np.stack((x,x+1,-x,-x-1),axis=2)))
    def prob(obs):return expit(forward(parent[3],np.concatenate([x[:,:,None],obs],axis=2)))[:,:,0]
    return b,d,previous,prob(base),prob(base+b[:,:,None]*model(parent)),active
def extended(g,r,parent,data):
    t,e,k,sign,x,b,d,previous,off,on,_,active=generate(g,r,parent)
    tail=extension(g,r,parent,k,sign)
    b,d,previous,off,on,active=[np.concatenate((a[e:],v)) for a,v in zip([b,d,previous,off,on,active],tail)]
    prior=forward(parent[1],np.eye(3)).ravel()
    Q=4
    continued=Continued(parent[1],np.random.default_rng(g+400+r),Q)
    pre=np.broadcast_to(np.r_[prior,.25,.25,.25,.25],(C-1,Q,K)).copy()
    pre[:,:,1]=.25
    history=History(pre,np.broadcast_to(PRICES,pre.shape),np.broadcast_to(np.arange(K)<3,pre.shape))
    def item(name):return data[str(r)+'/'+name]
    for h in range(e):
        a=np.repeat(item('action')[h,:,0:1],Q,axis=1)
        l=np.repeat(item('seen')[h,:,0:1],Q,axis=1)
        continued.feed(a[0],l[0],continued.values())
        history.feed(a[1:],l[1:])
    for name,p in continued.par.items():assert np.array_equal(item(str(e)+'/selector/'+name)[0],p[0])
    weights=np.repeat(item(str(e)+'/B')[:,0:1],Q,axis=1)
    idx,jdx=np.indices((C,Q))
    actions=np.empty((L,C,Q),'u1')
    losses=np.empty((L,C,Q))
    truth=np.empty_like(losses)
    policy=data['policy']
    scores0=np.empty((C,Q,K))
    stream=hashlib.sha256();digest(stream,b,d,previous,off,on,active)
    for h in range(L):
        score=continued.values()
        features=history.features();features[1,:,:,3]=0.
        pscore=mlp(features[:2],np.broadcast_to(policy,(2,DIM)))
        action=np.zeros((C,Q),int)
        action[0]=score.argmin(1)
        action[1:3]=pscore.argmin(2)
        action[3]=history.smooth[2].argmin(1) if (e+h)%16 else 2+((e+h)//16)%5
        if h==0:
            scores0[0]=score;scores0[1:3]=pscore;scores0[3]=history.smooth[2]
            assert np.all(action==action[:,:1])
            action[:,2:]=2
        chosen=np.maximum(action-3,0)
        sig=active[h][chosen]*(action>=3)[:,:,None]
        pred=expit(weights[idx,jdx,chosen][:,:,None]*sig)
        p=np.where((action==0)[:,:,None],previous[h],np.where((action==2)[:,:,None],
                      np.stack([on[h],off[h],on[h],off[h]]),pred))
        paid=((p-d[h])**2).mean(2)+PRICES[action]
        weights[idx,jdx,chosen]-=3.5*((pred-d[h])*sig).mean(2)
        continued.feed(action[0],paid[0],score)
        history.feed(action[1:],paid[1:])
        actions[h]=action;losses[h]=paid;truth[h]=((p-b[h])**2).mean(2)
    for name,a in [('action',actions),('loss',losses),('truth_loss',truth)]:
        assert np.array_equal(a[:192,:,:2],item(name)[e:,:,:2]),(g,r,name)
    out=dict(action=actions,loss=losses,truth_loss=truth,final_B=weights,scores0=scores0,events=(b+2*(b^d)).astype('u1'))
    for key,v in continued.par.items():out['final_selector/'+key]=v
    return stream.hexdigest(),out
def path2(i):return ROOT/f"artifacts/long_{pool[i]['seed']}.zip"
def run_long(i,mode):
    assert i in range(len(pool)) and mode in ('fit','verify')
    path=path2(i)
    if mode=='fit':assert not path.exists()
    meta,data=read(archive(i));parent=parents(pool[i])
    more={};streams=[]
    for r in range(R):
        h,out=extended(meta['seed'],r,parent,data)
        streams.append(h)
        more.update({str(r)+'/'+k:v for k,v in out.items()})
    m=dict(seed=meta['seed'],streams=streams,continuation=L,controllers=CONTROLLERS,
           worlds=['restored','permanent','prompt_restored','prompt_permanent'],
           original=hashlib.sha256(archive(i).read_bytes()).hexdigest())
    if mode=='fit':save(path,m,more)
    m2,obs=read(path);assert m==m2;same(more,obs)
    print(i,m['seed'],mode,'OK',m['original'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':run_long(int(sys.argv[1]),sys.argv[2])
