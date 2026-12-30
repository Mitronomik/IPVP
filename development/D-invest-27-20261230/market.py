"""One opportunity per presented context. Only an observed net payment reaches the learner."""
from allocate import *
def prior(tag,*keys):
    with np.load(prior_dir(25)/f'{tag}.npz') as u:return [u[k] for k in keys]
def context(x):
    # x [seed,row,slot,8]. Remove A and rank. Slot order is contract order in mixed worlds.
    out=[]
    for price in PRICES:
        order=np.argsort(price,kind='stable')
        z=np.concatenate([x[...,2:],np.broadcast_to((price==4)[:,None],(*x.shape[:-1],1))],axis=-1)
        out.append(z[:,:,order].reshape(*x.shape[:2],14))
    return np.stack(out,axis=1)
def bscore(s,a,qty,c):
    return score(read(f'B{s}'),np.stack(np.broadcast_arrays(a,qty/10,c==4),axis=-1))
