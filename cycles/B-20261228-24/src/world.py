"""Generate independent blocks. The controller never imports the world generator."""
import numpy as np
from scipy.special import comb

def blocks(seed,n,history,heldout,targets):
    rng=np.random.default_rng(seed)
    length=16+history+targets
    # bits 0..5: T, F, H, u, v, order of the two opposite initial reports
    raw=rng.integers(64,size=(n,length),dtype='u1')
    raw[:,:16]=(raw[:,:16]&39)|(np.arange(16,dtype='u1')%4<<3)
    p,q=(.78,.70) if heldout else (.82,.68)
    good=rng.binomial(5,p,(n,length)).astype('u1')
    other=rng.binomial(5,q,(n,length)).astype('u1')
    law=rng.integers(2,size=n,dtype='u1')*3
    if heldout:
        law+=2
    else:
        law+=rng.integers(2,size=n,dtype='u1')
    return dict(raw=raw,counts=good+8*other,law=law)

def signals(d,mode,internal=False):
    raw=d['raw']
    code=mode[:,None]
    t=(raw&1).astype(bool)
    f=(raw&2)>0
    secret=(raw&4)>0
    z=(raw>>3)&3
    u,v=z&1,z>>1
    law=d['law'][:,None]
    goal=np.where(law%3==0,u,np.where(law%3==1,v,u^v))^(law//3)
    y=np.where(code==2,goal,np.where(code==3,secret,t)).astype(bool)
    a=(d['counts']&7).astype(int)
    b=(d['counts']>>3).astype(int)
    source=t if internal else np.where(code==1,f,t)
    main=np.where(source,a,5-a)
    if internal:
        # A healthy device, but software selects another input carrying F.
        main=np.where(code==1,np.where(f,a,5-a),main)
    alt=np.where(t,b,5-b)
    return z,main,alt,y,(raw>>5).astype(bool)

def majority(p):
    return sum(comb(5,k)*p**k*(1-p)**(5-k) for k in range(3,6))
