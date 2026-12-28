"""25R matched-energy diagnostic with frozen weights and independent comparisons."""
import numpy as np
from pathlib import Path
import sys,hashlib
from cohort import ROOT,POOL
from apparatus25 import CODES,edit,predict
from learner import read,save,GRID,EDIT
from generate import programs
from metrics import summarize

def experiment(seed,d):
    rng=np.random.default_rng(seed+451)
    n=256
    amp=rng.choice(np.array([-38,-32,-24,-18,18,24,32,38],'i1'),n)
    key=rng.integers(8,size=n,dtype='i1')
    noise=rng.integers(-3,4,(n,8),dtype='i1')
    signs=rng.choice(np.array([-1,1],'i1'),size=(n,8,5))
    fresh=rng.choice(np.array([-8,-6,-4,-2,2,4,6,8],'i1'),size=(n,32,5))
    archive=rng.choice(np.array([-8,-6,-4,-2,2,4,6,8],'i1'),size=(n,32,5))
    out=dict(amp=amp,key=key,noise=noise,signs=signs,fresh=fresh,archive=archive)
    ix=np.repeat(np.arange(n),3)
    f=np.tile([2,3,4],n)
    key=key[ix]
    alt=np.where(f==2,(key+1)%8,key)
    base=np.tile(d['base'],(len(ix),1))
    pre=edit(base,key,f,amp[ix]/100.)
    x=fresh[ix]/10.
    old=archive[ix]/10.
    old[f==3,:,3]=0.
    old[f==4,:,4]=0.
    def error(state,x,k):
        gap=predict(state,x,k,np.zeros(len(ix)))-predict(base,x,k,np.zeros(len(ix)))
        return (gap*gap).mean(1)
    before=error(pre,x,key)
    a,net=programs(d['theta'][0])
    size=np.sqrt((a*a).mean(0))
    stats={}
    for tag,matrix in [('own',a),('learned',a),('random',signs*size),('orthogonal',CODES[:,:5]*size)]:
        m=np.broadcast_to(matrix,(n,8,5))
        assert np.allclose((m*m).sum(1),(a*a).sum(0)) and np.abs(m).max()<=.5
        w=np.broadcast_to(net,(n,8,5)) if tag=='own' else (
            -m@np.linalg.inv(m.transpose(0,2,1)@m+.025*np.eye(5)))
        response=(predict(pre,m[ix],key,0.*ix)-predict(base,m[ix],key,0.*ix)).round(10)+noise[ix]/100.
        p=(response[:,None,:]@w[ix])[:,0]
        j=np.abs(p).argmax(1)
        v=p[np.arange(len(ix)),j]
        loc=np.where(v*v>EDIT,j,5)
        step=np.where(loc==5,0.,GRID[np.abs(GRID-v[:,None]).argmin(1)])
        state=edit(pre,key,loc,step)
        after=error(state,x,key)
        past=error(state,old,alt)
        success=(loc==f)&(after<=.1*before)&(past<=.0001)
        stats[tag+'_success']=success.mean()
        stats[tag+'_after']=after.mean()
        stats[tag+'_preserved']=(past<=.0001).mean()
        out[tag+'_loc']=loc.astype('i1')
        out[tag+'_step']=np.rint(step*100).astype('i1')
        out[tag+'_success']=success
    for other in ['random','orthogonal']:
        stats['learned_vs_'+other]=stats['learned_success']-stats[other+'_success']
    return stats,out

def run(dest):
    arrays={}
    parents=[]
    rows=[]
    for info in POOL:
        path=ROOT/f"artifacts/learned_{info['seed']}.zip"
        parents.append(hashlib.sha256(path.read_bytes()).hexdigest())
        _,d=read(path)
        res,out=experiment(info['seed'],d)
        for k,v in out.items():
            arrays.setdefault(k,[]).append(v)
        rows.append(dict(**info,**res))
    save(dest/'geometry.zip',dict(seed=[r['seed'] for r in POOL],source=parents),
         {k:np.stack(v) for k,v in arrays.items()})
    summarize(rows,dest,'geometry_')
if __name__=='__main__':
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
