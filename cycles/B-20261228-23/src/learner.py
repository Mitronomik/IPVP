"""Neural action values from logged payoffs. No causal evaluator imported here."""
import sys
import numpy as np
from cohort import P, OLD
sys.path.extend([str(P.parent/'B-20261228-21/src'),str(OLD/'src')])
from neural import Adam,grad,init,output
from apparatus import read,save,same

def candidates(n):
    return np.stack(np.triu_indices(n,1),-1).astype('i1')

def pins(board,action):
    idx=candidates(board.shape[2])[action]
    x=board[np.arange(len(board))[:,None],:,idx].transpose(0,2,1)
    return (2.*x-1.)*(action>=0)[:,None,None]

def observed(board,act,y):
    # Missing observation is encoded as three zeros.
    col=np.broadcast_to((2.*y-1.)[:,None,None],(len(board),4,1))
    return np.concatenate([pins(board,act),col*(act>=0)[:,None,None]],2)

def features(board,a,y,b,z=None):
    prev=observed(board,a,y)
    last=pins(board,b) if z is None else observed(board,b,z)
    return np.concatenate([prev,last],2)

def encode(m,x,guess):
    h=np.tanh(x@m['u']+m['c'])
    pooled=h.mean(1)
    if guess is None:
        return h,pooled
    # A proposal designates one candidate, or no candidate (abstention).
    ref=h[np.arange(len(h)),guess%4]*(guess<4)[:,None]
    return h,np.c_[pooled,ref,2.*(guess==4)-1.]

def predict(m,x,guess=None):
    return output(m,encode(m,x,guess)[1])

def fit(seed,x,feedback,guess=None):
    rng=np.random.default_rng(seed)
    response=guess is not None
    depth=24
    net=init(rng,depth*2+1 if response else depth,24)
    net['u']=rng.normal(0,.52,(x.shape[-1],depth))
    net['c']=rng.normal(0,.32,depth)
    head={k:net[k] for k in ['w','b','v','a']}
    opt=Adam()
    trace=[]
    steps=3000 if response else 2200
    for j in range(steps):
        idx=rng.integers(len(x),size=160)
        q=guess[idx] if response else None
        h,pooled=encode(net,x[idx],q)
        err=output(head,pooled)-feedback[idx]
        g,back=grad(head,pooled,err/len(idx))
        dh=np.repeat(back[:,None,:depth]/4,4,axis=1)
        if response:
            dh[np.arange(len(idx)),q%4]+=back[:,depth:depth*2]*(q<4)[:,None]
        du=(dh*(1.-h*h)).reshape(-1,depth)
        g['u']=x[idx].reshape(-1,x.shape[2]).T@du
        g['c']=du.sum(0)
        opt.step(net,g,.008 if j<steps*.75 else .001)
        trace.append((err*err).mean())
    return net,np.array(trace)

def report(m,board,a,y,b,z):
    x=features(board,a,y,b,z)
    costs=np.stack([predict(m,x,np.full(len(a),j)) for j in range(5)],1)
    return costs.argmax(1).astype('i1')

def choose(m,board,a,y):
    def block(board,a,y):
        pairs=candidates(board.shape[2])
        n,k=len(a),len(pairs)
        h=observed(board,a,y)
        prev=np.broadcast_to(h[:,None],(n,k,4,3))
        pins=2.*board[:,:,pairs].transpose(0,2,1,3)-1.
        x=np.concatenate([prev,pins],3).reshape(-1,4,5)
        score=predict(m,x).reshape(n,k)
        score[a[:,None]==np.arange(k)]=-np.inf
        return score.argmax(1).astype('i1')
    return np.concatenate([block(board[j:j+512],a[j:j+512],y[j:j+512])
                           for j in range(0,len(a),512)])
