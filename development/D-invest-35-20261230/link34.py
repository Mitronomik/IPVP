"""Immutable imports for the D34 paired comparison. Run in the D35 directory."""
from pathlib import Path
import hashlib,sys,itertools
import numpy as np
B=Path('../D-invest-34-20261230')
if not B.is_dir():B=Path('../invest34')
for line in Path('D34.sha256').read_text().splitlines():
    digest,f=line.split('  ')
    assert hashlib.sha256((B/f).read_bytes()).hexdigest()==digest,f
sys.path.insert(0,str(B.resolve()))
import agent as base
from sim import SEEDS,T,read,save,write,rows,check,token
PERM=np.array(list(itertools.permutations(range(3))),dtype='i1') # logical -> physical
BLOCKS=range(2001,2013)
def rand(k,i):return np.random.default_rng([2026123035,k,i])
def old(f):
    with np.load(B/'raw'/(f+'.npz')) as z:return dict(z)
def rotated(j,eligible):
    p,m,y,a,g=base.env(base.tape(j,eligible))
    n=p.shape[1];ix=np.arange(n)
    ids=rand(1,j).integers(6,size=n,dtype='i1')
    ports=PERM[ids]
    def relabel(arr):
        z=arr.copy()
        for k in range(3):z[:,ix,ports[:,k]]=arr[:,:,k]
        return z
    out=(p,relabel(m),relabel(y),a,ports[ix,g])
    return out,ids
