"""New paired tapes. Outputs chosen before outcome arrays are accessed."""
from fit import *
def predict(h,v,weights):
    return np.stack([np.stack([net(unpack(w),inputs(h,v,arm))[0]*128 for w in weights[k]]) for k,arm in enumerate(ARMS)])
def forks(block,W,twins):
    if twins:
        h=np.repeat(np.tile(IDS,3),64);s=h*0;v=F[s,h].copy()
        v[256:512,5]=.25;v[512:,16]=.25
    else:s,h,d,v=contexts(rng(block,10),256)
    n=len(h)
    scores=predict(h,v,W)
    if twins:
        assert np.array_equal(scores[[0,2]],np.tile(scores[[0,2],:,:256,:],(1,1,3,1)))
    c,p,u,b=world(rng(block,12 if twins else 11),256)
    if twins:c,p,u,b=[np.concatenate([item]*3) for item in (c,p,u,b)]
    logs=[]
    for change in (c*0+100,c):
        pay,sig=tape(u,b,change)
        logs.append(np.stack([rollout(s,h,v,np.full(n,j),pay,sig) for j in range(6)]))
    return dict(s=s,h=h,v=v,scores=scores,c=c,log=np.stack(logs))
def natural(block,W):
    c,p,u,b=world(rng(block,13),64,96)
    # First opportunity along the unaltered history. The advisor only acts once.
    lookup=predict(np.tile(np.arange(512),5),F.reshape(-1,17),W).argmax(-1).reshape(15,5,512)
    lookup=np.concatenate((lookup,np.zeros_like(lookup[:1])))
    out=[]
    for change in (c*0+100,c):
        pay,sig=tape(u,b,change,1)
        n=16*5*64
        method,base,stream=np.indices((16,5,64)).reshape(3,n)
        h=np.ones(n,int);age=np.zeros(n,int);run=np.zeros(n,int)
        when=np.full(n,-1);action=np.zeros(n,int);due=np.full(n,-1);key=np.zeros(n,int)
        log=np.zeros((n,96,4),'i1')
        for t in range(96):
            regular=F[base,h,age]>0
            offer=(age==4)&(run==4)&(MEM[h,-1]==-1)&~regular&(when<0)
            when[offer]=t;key[offer]=h[offer]
            action[offer]=lookup[method[offer],base[offer],h[offer]]
            order=offer&(action>0)
            due[order]=t+TIMES[action[order]]-4
            special=(due==t)&~regular
            buy=regular|special
            due[buy]=-1
            signals=sig[stream,t]*buy[:,None]
            log[:,t,0]=regular+2*special
            log[:,t,1]=pay[stream,t]*buy+3*special-3*order
            log[:,t,2:]=signals
            h,age=update(h,age,signals)
            run=np.where(buy,0,run+1)
        out.append((log.reshape(16,5,64,96,4),*[x.reshape(16,5,64).astype('i2') for x in (when,key,action)]))
    return dict(c=c,**{name:np.stack(item) for name,item in zip(['log','when','key','action'],zip(*out))})
if __name__=='__main__':
    check('LOCK.sha256')
    W=read('weights')['path'][:,:,-1]
    for b in BLOCKS:
        items={}
        for prefix,part in [('x',forks(b,W,False)),('z',forks(b,W,True)),('n',natural(b,W))]:
            items.update({prefix+k:v for k,v in part.items()})
        save(str(b),**items)
        print(b,'saved',flush=True)
