"""Fresh potential tapes after Git commitment. A candidate gets the same prefix across methods."""
from policy import *
import hashlib
def check_lock():
    for line in Path('LOCK.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
def confirm(b):
    z=read(f'bank{b}');ids=z['ids63'].reshape(-1,63)
    locks=read(f'lock{b}')
    # Potential fresh outcomes only for unique eligible nominees, in bank-index order.
    need=[]
    for key,c in locks.items():
        if key.endswith('_cand'):
            row,col=np.where(c[:,:4]>=0)
            need.extend(ids[row,c[row,col]])
    idx=np.unique(need)
    parts=[];obs=[];ff=[]
    for t in range(8):
        ar,x=sample(b,41+t,5,z['gaps'][idx])
        parts.append(ar);obs.append(x)
        if t%2:ff.append(features(np.concatenate(obs,axis=3))[:,0])
    f=np.stack(ff)
    A=np.stack([score(read(f'A{s}'),f) for s in SEEDS])
    save(f'fresh{b}',idx=idx,f=f,A=A,**{k:np.stack([t[k] for t in parts]) for k in parts[0]})
    print(b,len(idx),flush=True)
if __name__=='__main__':
    check_lock()
    for b in BLOCK:confirm(b)
