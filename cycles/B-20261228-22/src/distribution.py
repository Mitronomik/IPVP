"""22R. Integrate over hidden intermediate binary states without any true edges."""
from pathlib import Path
import numpy as np
import sys
from model import read,save
from cohort import ROOT,POOL
from metrics import write,interval
from forks import forward,STATES,TAGS

def integrate(m,target):
    # Four blocks of 16 rows, one per sustained action.
    n=len(target)
    preds=forward(m,np.broadcast_to(STATES,(n,64,6))).reshape(n,4,16,1,4)
    state=STATES[:16,2:]
    kernel=np.where(state[None,None,None],preds,1.-preds).prod(-1)
    assert np.abs(kernel.sum(-1)-1.).max()<1.e-12
    dist=kernel[:,:,0:1,:]
    for _ in range(2):
        dist=dist@kernel
    return (dist[:,:,0,:]*state[:,target].T[:,None,:]).sum(2)

def score(d):
    out={}
    archive={}
    rows=np.arange(len(d['x']))
    for tag in TAGS[:4]:
        name=tag.split('_')[0]
        m={k:d[tag+'_'+k] for k in ['w','b','u','c'] if tag+'_'+k in d}
        pred=integrate(m,d['order'][:,3])
        act=np.stack([pred.argmin(1),pred.argmax(1)],1)
        p=d['p_'+name]
        val=np.stack([1.-p,p],axis=1)
        archive[tag+'_p']=pred
        archive[tag+'_action']=act.astype('i1')
        rank=np.sort(val,axis=2)
        small=rank[:,:,-1]-rank[:,:,-2]<.1
        if name=='gate':
            assert (small.sum(1)==1).all()
        else:
            assert small.all()
        for how,action in [('point',d[tag+'_act']),('dist',act)]:
            v=val[rows[:,None],[0,1],action]
            regret=rank[:,:,-1]-v
            best=regret<=1.e-10
            for k,sub in [('all',np.ones_like(small))]+([('near',small),('far',~small)] if name=='gate' else []):
                key=tag+'_'+how+'_'+k+'_'
                out[key+'best']=best[sub].mean()
                out[key+'loss']=regret[sub].mean()
                out[key+'large']=(regret[sub]>.1).mean()
                out[key+'success']=v[sub].mean()
        for k in ('best','large','success'):
            out[tag+'_delta_'+k]=out[tag+'_dist_all_'+k]-out[tag+'_point_all_'+k]
    return out,archive

def summarize(dest):
    rows=[]
    arrays={}
    for info in POOL:
        _,d=read(ROOT/f"artifacts/forks_{info['seed']}.zip")
        metrics,preds=score(d)
        rows.append(dict(**info,**metrics))
        for k,v in preds.items():
            arrays.setdefault(k,[]).append(v)
    write(dest/'integration_systems.csv',rows)
    summary=[]
    for g in ('16','16F','pilot'):
        subset=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==g]
        for k in metrics:
            values=np.array([r[k] for r in subset])
            mean,lo,hi=interval(values,False)
            summary.append(dict(group=g,metric=k,n=len(values),mean=mean,lo=lo,hi=hi,
                                minimum=min(values),maximum=max(values)))
    write(dest/'integration_summary.csv',summary)
    save(dest/'distribution.zip',dict(series='22R',index=[i['seed'] for i in POOL]),
         {k:np.stack(v) for k,v in arrays.items()})

if __name__=='__main__':
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results')
