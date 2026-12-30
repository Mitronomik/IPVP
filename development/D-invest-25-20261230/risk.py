"""Archived feedback, potential tapes and learned risk bottleneck."""
from screen import *
import hashlib
PRICES=np.array([[4,1],[1,4],[1,1],[4,4]])
MODES=['Net','Flip','Blind','Mean','Equal','First','Second','Price','Risk','Zero']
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
def predict(s,x,c):
    return np.maximum(score(read(f'L{s}'),cat(x,(c==4).astype(float))),0.)
