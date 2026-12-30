"""All relevant count states. A backup sees only predicted probabilities."""
from learn import *
import math
def graph():
    states=np.array([(a,b,c,k-a-b-c) for k in range(47) for a in range(k+1)
                     for b in range(k-a+1) for c in range(k-a-b+1)],dtype='i2')
    assert len(states)==math.comb(50,4)
    ix=np.full((47,)*4,-1,dtype='i4')
    ix[tuple(states.T)]=np.arange(len(states))
    kids=ix[tuple((states[:math.comb(49,4),None,:]+np.eye(4,dtype=int)).transpose(2,0,1))]
    assert (kids>=0).all()
    return states,ix,kids
def plan(p,kids):
    out=[p]
    for h in range(2,9):
        n=math.comb(51-h,4)
        after=out[-1].min(1)[kids[:n]].reshape(n,2,2)
        out.append(p[:n]*(1+after[:,:,1])+(1-p[:n])*after[:,:,0])
    return out
def prediction(states,s):
    if s=='known':
        # Equal independent prior on .1 /.5 for each method.
        logodds=states[:,::2]*np.log(1.8)+states[:,1::2]*np.log(.2)
        return .5-.4*model.sig(logodds)
    z=load(f'mlp_{s}')
    w=[z[f'w{i}'] for i in range(6)]
    return np.vstack([model.sig(apply(states[i:i+4096],w)[0]) for i in range(0,len(states),4096)])
def prepare():
    states,ix,kids=graph()
    print('states',len(states))
    for s in (*SEEDS,'known'):
        q=plan(prediction(states,s),kids)
        assert len(q[7])==math.comb(43,4)
        save(f'plan_{s}',sha=[digest(x) for x in q],
              actions=np.stack([q[h][:len(q[-1])].argmin(1) for h in (0,-1)]).astype('u1'))
if __name__=='__main__':prepare()
