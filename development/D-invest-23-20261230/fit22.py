"""Payoff and incremental value regressions, using the prior training archive only."""
from net import *
def prior_dir(n):
    base=Path('../invest'+str(n))
    if not base.exists():base=Path('../D-invest-'+str(n)+('-20261230' if n==22 else '-20261229'))
    return base/'raw'
def inputs(x):
    v=x[...,0].sum(-1).mean(2)/20
    return np.concatenate([features(x),np.stack([v.mean(-1),v.std(-1),(v>0).mean(-1)],-1)],-1)
def gate(p,m,f):
    return np.concatenate([np.stack([p,m,p-m,abs(p-m),f[...,0],f[...,0]==.1],-1),f[...,33:]],-1)
