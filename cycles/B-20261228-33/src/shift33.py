"""33B. Shift the common success rate while preserving expected advantage."""
import sys
import numpy as np
from pathlib import Path
from family33 import ROOT,ROWS,path,read,save,same,digest,summarize,gates
from run33 import take
from revise import SIZES,COST,rates
STEPS=(-4,-2,0,2,4)
KEYS=('low4','low2','base','high2','high4')
FILE=ROOT/'artifacts/shift.zip'

def trial(row):
    _,d=read(path(row))
    observed=d['exam_counts'][[0,2],:,:3]
    gain=d['exam_gain'][[0,2]]
    p=np.stack([np.full_like(gain,.5),.5+gain],axis=-1)[:,:,None,:]
    judge=take(d,'new')
    rng=np.random.default_rng([row['seed'],334])
    x=[]
    for step in STEPS:
        if step<0: shifted=observed-rng.binomial(observed,-step*.01/p)
        elif step>0: shifted=observed+rng.binomial(SIZES[:3,None]-observed,step*.01/(1-p))
        else: shifted=observed
        x.append(shifted)
    x=np.array(x,dtype=np.int16)
    y=rates(x)
    f=lambda u:gates(judge,u.reshape(*u.shape[:-2],6))
    score=f(y)
    np.testing.assert_allclose(score[2],d['exam_score'][0,[0,2]],rtol=0,atol=1.e-13)
    masked=[]
    for j in (0,1):
        m=y[2].copy()
        m[:,:,:,j]=.5
        masked.append(f(m))
    levels=np.array([.46,.50,.54])
    exact=gates(judge,np.tile(np.stack([levels,levels+.04],axis=1),(1,3)))
    return dict(counts=x,score=score,masked=np.stack(masked),exact=exact)

def generate():
    data=[trial(r) for r in ROWS]
    return dict(steps=list(STEPS),seeds=[r['seed'] for r in ROWS],sources=[digest(path(r)) for r in ROWS]),{
        k:np.stack([d[k] for d in data]) for k in data[0]}

def score(dest):
    meta,data=read(FILE)
    rows=[]
    for i,row in enumerate(ROWS):
        assert meta['sources'][i]==digest(path(row))
        d={k:v[i] for k,v in data.items()}
        late=d['counts'][:,:,:,1:].sum(-2)/3072
        judge=d['score']>=.5
        r=dict(row)
        for key,b in dict(net=judge,fixed=late[...,1]>.52,relative=late[...,1]-late[...,0]>COST).items():
            for j,name in enumerate(KEYS):
                n,w=b[j].mean(1)
                r.update({name+'_'+key+'_N':n,name+'_'+key+'_W':w,name+'_'+key+'_balanced':(1+w-n)/2,
                          name+'_'+key+'_change':(b[j]!=judge[2]).mean()})
        for j,k in enumerate(('prior','candidate')):
            r[k+'_mask_change']=((d['masked'][j]>=.5)!=judge[2]).mean()
            r[k+'_mask_response']=abs(d['masked'][j]-d['score'][2]).mean()
        for j,k in enumerate(('low4','base','high4')):
            r[k+'_p']=d['exact'][j]
            r[k+'_take']=int(d['exact'][j]>=.5)
        rows.append(r)
    summarize(rows,dest,'shift_')

if __name__=='__main__':
    if sys.argv[1]=='score': score(Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
    else:
        meta,data=generate()
        if sys.argv[1]=='fit': save(FILE,meta,data)
        else: assert sys.argv[1]=='verify'
        stored,arrays=read(FILE)
        assert meta==stored
        same(data,arrays)
        print(len(ROWS),digest(FILE),'OK')
