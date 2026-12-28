"""Freeze all local transition models before generating any test panel."""
import hashlib,sys
import numpy as np
from cohort import ROOT,P,POOL
from model import read,save,same,features,fit,transition,discover,plan,table
from world import training,panel,outcomes

def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def run(i,mode):
    assert 0<=i<len(POOL) and mode in ('fit','verify')
    info=POOL[i]
    seed=info['seed']
    path=ROOT/f'artifacts/run_{seed}.zip'
    if mode=='fit':
        assert not path.exists()
    parent=P/f"artifacts/natural_{info['parent']}.zip"
    old=read(parent)[1]
    m={k[6:]:v for k,v in old.items() if k.startswith('model_')}
    data=training(seed)
    tq,tr=features(m,data['train'])
    data['train_q']=tq
    models={}
    h=hashlib.sha256()
    for j,k in enumerate(['state','open','raw']):
        models[k],data['loss_'+k]=fit(seed+20+j,k,tq,tr,data['action'],data['y'])
        for name,w in sorted(models[k].items()):
            h.update(w.tobytes())
            data[k+'_'+name]=w
    d=panel(seed,data['key'])
    data.update(d)
    src,mid,target,dummy=d['order'].T
    r=np.arange(len(src))
    for label,x,y in [('active','drive','meter'),('paired','drive','twin_meter'),
                      ('passive','common','passive_meter')]:
        data['weights_'+label],data['edges_'+label]=discover(d[x],d[y])
    edges=data['edges_active']
    q,raw=features(m,d['history'])
    data['q']=q
    for case in ['base','short','reverse','twin']:
        data['p_'+case],data['actual_'+case]=outcomes(d,case)
    def record(label,p):
        data['est_'+label]=p
        data['act_'+label]=p.argmax(-1).astype('i1')
    qs=q.copy()
    qs[r,src]=1.-qs[r,src]
    qd=q.copy()
    qd[r,dummy]=1.-qd[r,dummy]
    for k,mk in models.items():
        f=transition(mk,k,q,raw)
        data['local_'+k]=f
        record(k,plan(edges,f,target))
        record(k+'_twin',plan(data['edges_paired'],f,target))
        record(k+'_short',plan(edges,f,target,src))
        if k!='raw':
            for tag,z in [('swap',qs),('dummy',qd),('off',np.full_like(q,.5))]:
                record(k+'_'+tag,plan(edges,transition(mk,k,z,raw),target))
    f=data['local_state']
    record('known',plan(d['graph'],f,target))
    record('passive',plan(data['edges_passive'],f,target))
    record('last',f[r,target])
    record('rule',plan(edges,table(data['train'],data['action'],data['y'],d['history']),target))
    # No warning or fresh samples after changing the first device's local law.
    record('reverse',data['est_state'])
    meta=dict(**info,source=digest(parent),weights=h.hexdigest(),schema=1)
    if mode=='fit':
        save(path,meta,data)
    saved,arrays=read(path)
    assert saved==meta
    same(data,arrays)
    print(i,seed,mode,'OK',h.hexdigest(),digest(path),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
