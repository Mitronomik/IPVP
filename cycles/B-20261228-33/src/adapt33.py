"""33C. Continue learning from the checkpoint, varying only the common success rate."""
from pathlib import Path
import numpy as np
import sys
from family33 import ROOT,ROWS,PREV,path,source,read,save,same,digest,summarize,gates
from run33 import take,effects
from revise import COST,SIZES,rates,learn
LEVELS=(42,46,50,54,58)
NAMES=('before','varied','constant','shuffled','relative')

def sample(rng,background,gain):
    p=np.repeat(np.asarray(background)[...,None,None],2,-1)
    p=p+np.stack([np.zeros_like(gain),gain],-1)
    return rng.binomial(SIZES[:p.shape[-2],None],p).astype(np.int16)

def run(i):
    row=ROWS[i]
    p=path(row)
    _,d=read(p)
    _,parent=read(source(PREV[i]))
    before=take(d,'new')
    practice=take(parent,'practice')
    rng=np.random.default_rng([row['seed'],335])
    ids=rng.choice(np.flatnonzero(practice['mode']==0),4096)
    strength=(rng.random((2,len(ids)))<.5)*rng.uniform(.09,.17,(2,len(ids)))
    gain=strength[[0,1,1,1]].T*effects(practice,np.arange(len(practice['mode'])))[ids,None]
    baseline=rng.uniform(.47,.53,len(ids))
    constant=sample(rng,np.full(len(ids),.5),gain)
    varied=sample(rng,baseline,gain)
    perm=rng.permutation(len(ids))
    order=rng.integers(len(ids),size=(480,256))
    logs=dict(train_id=ids,train_strength=strength,train_background=baseline,train_perm=perm,
              constant_counts=constant,varied_counts=varied)
    nets=[before]
    for k,data,y in [('varied',varied,varied[:,3]),('constant',constant,constant[:,3]),
                     ('shuffled',varied,varied[perm,3])]:
        m,curve=learn(before,data[:,:3],y,order)
        logs[k+'_history']=curve
        logs.update({k+'_'+key:v for key,v in m.items()})
        nets.append(m)
    rng=np.random.default_rng([row['seed'],336])
    advantage=d['exam_gain'][[0,2]]
    obs=np.stack([sample(rng,np.full(advantage.shape,k/100),np.repeat(advantage[...,None],3,-1))
                  for k in LEVELS])
    x=rates(obs).reshape(len(LEVELS),2,512,6)
    late=obs[:,:,:,1:].sum(-2)/3072
    test=[gates(m,x) for m in nets]+[(late[...,1]-late[...,0]>COST).astype(float)]
    logs.update(test_counts=obs,test_score=np.stack(test))
    return dict(**row,sha256=digest(p),levels=list(LEVELS),methods=list(NAMES)),logs

def score(dest):
    rows=[]
    for row in ROWS:
        m,d=read(path(row,'adapt'))
        assert m['sha256']==digest(path(row))
        r=dict(row)
        for k,b in zip(NAMES,d['test_score']>=.5):
            n,w=b.mean(2).T
            acc=(1+w-n)/2
            for j,level in enumerate(LEVELS):
                t=k+'_'+str(level)
                r.update({t+'_N':n[j],t+'_W':w[j],t+'_balanced':acc[j]})
            r[k+'_transfer']=acc[[1,3]].mean()
        for k in ('before','constant','shuffled','relative'):
            r['over_'+k]=r['varied_transfer']-r[k+'_transfer']
        r['pass']=int(min(r['varied_transfer'],r['varied_50_balanced'])>=.85 and
                      min(r['over_constant'],r['over_shuffled'])>=.20)
        rows.append(r)
    summarize(rows,dest,'adapt_')

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='score':
        score(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        i=int(sys.argv[2])
        file=path(ROWS[i],'adapt')
        if mode=='fit': assert not file.exists()
        meta,d=run(i)
        if mode=='fit': save(file,meta,d)
        else: assert mode=='verify'
        saved,arrays=read(file)
        assert meta==saved
        same(d,arrays)
        print(i,ROWS[i]['seed'],digest(file),'OK')
