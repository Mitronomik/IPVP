"""Neural action value functions. Interfaces exclude fault identities and target weights."""
import sys
import numpy as np
from cohort import P,OLD
sys.path.extend([str(P.parent/'B-20261228-21/src'),str(OLD/'src')])
from neural import Adam,grad,init,output
from apparatus import read,save,same
GRID=np.arange(-12,13)/25.
EDIT=.004
COST=.012

def learn(seed,x,gain,steps):
    rng=np.random.default_rng(seed)
    m=init(rng,x.shape[1],32)
    opt=Adam()
    trace=[]
    for j in range(steps):
        idx=rng.integers(len(x),size=192)
        err=output(m,x[idx])-10.*gain[idx]
        g,_=grad(m,x[idx],err/len(idx))
        opt.step(m,g,.009 if j<steps*.85 else .0012)
        trace.append((err**2).mean())
    return m,np.array(trace)

def design(code,cal):
    # Response to controlled nudges, correlation of the intended input profiles.
    corr=code.swapaxes(-1,-2)@code/8.
    collision=(np.abs(corr).sum((-2,-1))-5.)/20.
    follow=((cal/.20)**2).mean(-1)
    return np.stack([follow,collision],-1)

def audit_x(alarm,desc):
    return np.concatenate([np.abs(alarm[...,None])/.30,desc],-1)

def estimate_audit(m,alarm,desc):
    return output(m,audit_x(alarm,desc))/10.-COST

def choose_audit(m,alarm,desc):
    n,k=desc.shape[:2]
    q=estimate_audit(m,np.broadcast_to(alarm[:,None],(n,k)),desc)
    return np.c_[q,np.zeros(n)].argmax(1).astype('i1'),q

def projected(code,report):
    return (report[:,None,:]@code)[:,0,:]/4.

def edit_x(alarm,desc,signal,step):
    return np.stack(np.broadcast_arrays(alarm/.30,desc[...,0],desc[...,1],
                                        signal/.30,step/.30),-1)

def choose_edit(m,alarm,desc,signal):
    # The zero-step value is the reference for each proposed coordinate.
    jlist=[]
    steps=[]
    scores=[]
    for i in range(0,len(alarm),512):
        sl=slice(i,i+512)
        x=edit_x(alarm[sl,None,None],desc[sl,None,None,:],signal[sl,:,None],GRID)
        v=output(m,x.reshape(-1,5)).reshape(x.shape[:-1])/10.
        v=v-v[:,:,12:13]-EDIT
        v[:,:,12]=0.
        index=v.reshape(len(v),-1).argmax(1)
        jlist.append(np.where(index%25==12,5,index//25).astype('i1'))
        steps.append(GRID[index%25])
        scores.append(v.max((1,2)))
    return tuple(np.concatenate(item) for item in (jlist,steps,scores))
