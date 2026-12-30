"""Archived feedback, potential tapes and learned risk bottleneck."""
from screen import *
import hashlib
PRICES=np.array([[4,1],[1,4],[1,1],[4,4]])
MODES=['Net','Flip','Blind','Mean','Equal','First','Second','Price','Risk','Zero']
def archive(b):
    n=b//100+15
    with np.load(prior_dir(n)/f'bank{b}.npz') as u:
        if n==21:
            f=inputs(u['obs'][:,None,:,:10])[:,0]
            ids=u['ids10_63']
        else:
            f=inputs(gather(u['k'],u['bits']))[:,0]
            ids=u['ids63']
        gaps=u['gaps']
    with gzip.open(prior_dir(n)/(('truth' if n==21 else 'values')+str(b)+'.json.gz'),'rt') as h:
        J=np.array([float(Q(*map(int,v[0]))) for v in json.load(h)])
    p=np.stack([score(read(f'A{s}'),f[:,:33]) for s in SEEDS])
    return f,p,ids.reshape(-1,63),gaps,J

def nominate(f,p,ids):
    order=np.argsort(-p[:,ids],axis=2,kind='stable')[:,:,:2]
    who=np.take_along_axis(ids[None,:,:],order,axis=2)
    assert (who[...,0]!=who[...,1]).all()
    v=np.take_along_axis(p[:,ids],order,axis=2)
    x=np.concatenate([v[...,None],np.broadcast_to([0.,1.],v.shape)[...,None],
                      f[who][...,[33,34,35,3,4,5]]],axis=-1)
    return who,x
def trial(b,k,g):
    ar,x=sample(b,k,30,g)
    j=np.column_stack([np.arange(24).reshape(6,4),24+np.arange(6)]).ravel()
    digests=np.array([hashlib.sha256(ar[n].tobytes()).hexdigest() for n in ('tau','k','bits')])
    return x[:,0,:,j,:,:].transpose(1,2,0,3,4),digests
def tapes(b,gaps,who):
    idx=np.unique(who)
    obs,h=map(np.stack,zip(*(trial(b,k,gaps[idx]) for k in range(100,108))))
    assert obs.shape==(8,len(idx),2,30,4,2)
    fs=np.stack([features(obs[:,:,:,:n]) for n in [10,20,30]])
    # fs shape [size,repeat,id,33]
    a=np.stack([score(read(f'A{s}'),fs) for s in SEEDS])
    save(f'tape{b}',idx=idx,obs=obs,hashes=h,a=a)
    return idx,a

def cat(x,v):return np.concatenate([x,v[...,None]],axis=-1)
def reg(x,y,s,k):
    return fit(x.reshape(-1,x.shape[-1]),y.ravel(),s,k,(16,8),24)
def loss_model(s,x,j):
    u=np.stack([cat(x,np.full(j.shape,c)) for c in (0,1)])
    y=np.maximum(0,-j[None]*np.array([1.,4.])[:,None,None])
    net=reg(u,y,s,60)
    save('L'+str(s),**net,base=y.mean(axis=(1,2)))
def predict(s,x,c):
    return np.maximum(score(read(f'L{s}'),cat(x,(c==4).astype(float))),0.)
def value_data(b):
    f,p,ids,gaps,J=archive(b)
    who,x=nominate(f,p,ids)
    idx,a=tapes(b,gaps,who)
    out=[]
    for i,s in enumerate(SEEDS):
        j=J[who[i]]
        accepted=(np.take(a[i],np.searchsorted(idx,who[i]),axis=-1)>0).mean(axis=1)
        change=accepted[[0,2]]-accepted[1]
        price=np.broadcast_to(np.array([1,4])[:,None,None],(2,*j.shape))
        pay=np.where(j<0,j*price,j)
        raw=np.broadcast_to(x[i],(*price.shape,8))
        X=cat(raw,predict(s,raw,price))
        Y=change[:,None]*pay[None]
        out.append((X,Y,who[i],j,accepted))
    return out
def train():
    data=[]
    for b in range(601,613):
        f,p,ids,gaps,J=archive(b);who,x=nominate(f,p,ids)
        data.append((who,x,J[who]))
    w,x,j=[np.concatenate(t,axis=1) for t in zip(*data)]
    save('lossData',who=w,x=x,j=j,blocks=np.concatenate([np.full(v[0].shape[1],b) for b,v in enumerate(data,601)]))
    for i,s in enumerate(SEEDS):loss_model(s,x[i],j[i])
    data=[]
    bs=[*range(701,713),*range(801,813)]
    for b in bs:
        data.append(value_data(b))
        print(b,data[-1][0][0].shape,flush=True)
    for i,s in enumerate(SEEDS):
        cols=list(zip(*(t[i] for t in data)))
        X,Y,w,j,accepted=[np.concatenate(col,axis=k) for col,k in zip(cols,[1,2,0,0,1])]
        save(f'valueData{s}',x=X,y=Y,who=w,j=j,accepted=accepted,
            blocks=np.concatenate([np.full(len(t),b) for b,t in zip(bs,cols[2])]))
        for r,k in enumerate([10,30]):
            model=reg(X,Y[r],s,61+r)
            save(f'V{k}_{s}',**model)
            print(s,k,len(Y[r].ravel()),model['loss'][-1],flush=True)
if __name__=='__main__':train()
