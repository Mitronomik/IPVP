"""B33. Paired confirmation with the actual B32 candidates and their former judge."""
import numpy as np
import sys
from family33 import ROWS,PREV,path,source,read,save,same,digest,load,gates
from method import unit
from revise import SIZES,learn,evaluate,COST

MODES='NTWHDS'
METHODS=('new','early','shuffle','first','old','combined','all_cost','late_cost')

def take(data,phase):
    return {k[len(phase)+1:]:v for k,v in data.items() if k.startswith(phase+'_')}

def effects(d,ids):
    result=[]
    for j in ids:
        commands=unit(d['designed_table'][j,:,1:])[d['designed_groups'][j,-1024:]]
        result.append(.4*np.mean(d['hidden'][j,-1024:]*(commands@d['w'][j])))
    return np.array(result)

def counts(rng,n,p):
    return np.column_stack([rng.binomial(n,.5,len(p)),rng.binomial(n,.5+p)]).astype(np.int16)

def training(seed,d,old):
    rng=np.random.default_rng([seed,330])
    j=rng.choice(np.flatnonzero(d['mode']==0),4096)
    strength=(rng.random((2,len(j)))<.5)*rng.uniform(.09,.17,(2,len(j)))
    gain=strength*effects(d,np.arange(len(d['mode'])))[j]
    observed=np.stack([counts(rng,n,gain[int(b>0)]) for b,n in enumerate(SIZES[:3])],axis=1)
    pay=counts(rng,1024,gain[1])
    early=counts(rng,1024,gain[0])
    perm=rng.permutation(len(j))
    order=rng.integers(len(j),size=(480,256))
    logs=dict(train_id=j,train_strength=strength,train_counts=observed,train_pay=pay,
              train_early=early,train_perm=perm)
    models={}
    for k,target in zip(METHODS[:4],(pay,early,pay[perm],pay)):
        model,hist=learn(old,observed,target,order,k=='first')
        logs[k+'_history']=hist
        logs.update({k+'_'+key:v for key,v in model.items()})
        models[k]=model
    return models,logs

def exam(seed,d,old,models):
    rng=np.random.default_rng([seed,331])
    ids=np.repeat(np.flatnonzero(d['mode']<2),32)
    assert len(ids)==512
    base=effects(d,ids)
    np.testing.assert_allclose(base,d['designed_value'][ids]-.5,atol=1.e-14)
    def draw(s):
        return np.stack([counts(rng,n,base*s) for n in SIZES],axis=1)
    n,w,dose,strong=map(draw,(0,.12,.06,.65))
    t=n.copy()
    t[:,0]=w[:,0]
    h=w.copy()
    h[:,0]=n[:,0]
    samples=np.stack([n,t,w,h,dose,strong])
    gain=np.array([0,0,.12,.12,.06,.65])[:,None]*base
    scores=evaluate(old,models,samples[:,:,:3])
    cases=dict(exam_counts=samples,exam_id=ids,exam_gain=gain,exam_kind=d['mode'][ids],
               exam_score=np.stack([scores[k] for k in METHODS]))
    # Historical first-stage cases. Each redraw uses a fresh confirmation pair.
    ids=np.flatnonzero(d['mode']==3)
    ids=ids[np.argsort(d['rep'][ids])]
    assert len(ids)==8 and d['search'][ids].all()
    r=np.random.default_rng([seed,332])
    obs=r.binomial(1536,.5,(128,8,3,2)).astype(np.int16)
    obs[:,:,0]=(d['designed_compare'][ids]*256).astype(int)
    hist=evaluate(old,models,obs)
    np.testing.assert_array_equal(hist['old'][0]>=.5,d['adopt'][ids])
    cases.update(past_id=ids,past_counts=obs,past_old=d['adopt'][ids],past_score=hist['new'])
    return cases

def run(i):
    row=ROWS[i]
    p=source(PREV[i])
    meta,d=read(p)
    assert meta['seed']==row['parent']
    old=load(i)[-1]
    models,logs=training(row['seed'],take(d,'practice'),old)
    logs.update(exam(row['seed'],take(d,'exam'),old,models))
    logs.update({'old_'+key:v for key,v in old.items()})
    return dict(**row,modes=MODES,methods=list(METHODS),cost=COST,sizes=SIZES.tolist(),
                parent_sha256=digest(p)),logs

if __name__=='__main__':
    mode,index=sys.argv[1:]
    i=int(index)
    target=path(ROWS[i])
    if mode=='fit': assert not target.exists()
    meta,d=run(i)
    if mode=='fit': save(target,meta,d)
    else: assert mode=='verify'
    saved,arrays=read(target)
    assert meta==saved
    same(d,arrays)
    print(i,ROWS[i]['seed'],digest(target),'OK')
