"""29A. New scenes and frozen evaluations only. Never called by the learner."""
import sys
from pathlib import Path
import numpy as np
from registry import ROOT,ROWS,path
from apparatus import read,save,same
from run29 import forward,draw,view,SCALES
from score29 import write,trace,geometry,interval,accuracy

ARCHIVE=ROOT/'artifacts'/'diagnostic_29A.zip'
N=512
SHIFT=[0,.5,1,1.5,2]


def decompose(m,z):
    C=m['U']-m['U'].mean(1,keepdims=True)
    u,s,_=np.linalg.svd(C,full_matrices=False)
    assert s[1]>1.e-6 and s[2]<1.e-12
    proj=z@u[:,:2]@u[:,:2].T
    q=z@m['U']+m['e']
    np.testing.assert_array_equal(q.argmax(-1),(proj@m['U']+m['e']).argmax(-1))
    np.testing.assert_allclose(z@C,proj@C,atol=1.e-12)
    out={}
    for k,x in [('full',z),('projected',proj),('centered_Q',z@C)]:
        out[k+'_R']=geometry(x)['R']
    def energy(x):
        return np.array([np.sum((x[:,::2,0]-x[:,::2,1])**2),np.sum((x[:,0]-x[:,2])**2)])
    np.testing.assert_allclose(energy(proj)+energy(z-proj),energy(z))
    out['code_share'],out['world_share']=energy(proj)/energy(z)
    return out


def evaluate(r,raw):
    meta,d=read(path(r))
    m=trace(d,-1)
    arm=int(d['gate'][-1].argmax())
    assert arm==meta['key']
    scene=draw(np.random.default_rng([r['seed'],2901]),N)
    name='s'+str(r['seed'])+'_'
    for k,arr in zip(('levels','reference','order','gain','bias'),scene): raw[name+k]=arr
    rows=[]
    for i,scale in enumerate(SCALES):
        x=np.empty((N,3,2,6))
        for state,p in np.ndindex(3,2):
            x[:,state,p]=view(scene,np.full(N,state),np.full(N,1-2*p),np.full(N,arm),arm,i)
        a0=forward(m,x)[2].argmax(-1)
        for offset in (SHIFT if i==0 else [0]):
            v=np.stack([x,x])
            v[...,:4]+=np.array([-offset,offset])[:,None,None,None,None]
            v=v.reshape(2*N,3,2,6)
            formula=(v[...,1]-v[...,0])*np.sign(v[...,3]-v[...,2])
            rule=np.where(abs(formula)<.24,1,1-np.sign(formula))
            _,z,q=forward(m,v)
            a=q.argmax(-1)
            raw[name+scale+'_'+str(int(offset*10))]=a.astype(np.int8)
            row=dict(**r,scale=scale,offset=offset,**accuracy(a),
                     moving=(a[:,::2]==np.array([2,0])[None,:,None]).mean(),
                     reversed_action=(a[:,::2]==np.array([0,2])[None,:,None]).mean(),
                     stable=(a==np.tile(a0,(2,1,1))).mean(),
                     rule=accuracy(rule)['acc'],**decompose(m,z))
            if i==0:
                assert row['rule']==1.
                if offset==2: assert np.all(v[...,0]*v[...,1]>0)
            rows.append(row)
        v=x.copy()
        v[...,2:4]=x[...,3:1:-1]
        assert np.array_equal(v[..., :2],x[..., :2])
        a=forward(m,v)[2].argmax(-1)
        raw[name+scale+'_flip']=a.astype(np.int8)
        rows.append(dict(**r,scale=scale+'_flip',offset=0,**accuracy(a),
                         moving=(a[:,::2]==np.array([2,0])[None,:,None]).mean(),
                     reversed_action=(a[:,::2]==np.array([0,2])[None,:,None]).mean(),
                         stable=(a==a0).mean(),rule='',full_R='',projected_R='',centered_Q_R='',
                         code_share='',world_share=''))
    return rows


if __name__=='__main__':
    dest=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results'
    raw={}
    rows=[row for r in ROWS for row in evaluate(r,raw)]
    meta={'seeds':[r['seed'] for r in ROWS],'suffix':2901,'N':N,'offsets':SHIFT,
          'order':['negative_shift','positive_shift'],'scales':list(SCALES)}
    if sys.argv[1]=='record': save(ARCHIVE,meta,raw)
    else: assert sys.argv[1]=='verify'
    old,saved=read(ARCHIVE)
    assert old==meta
    same(saved,raw)
    write(dest/'diagnostic.csv',rows)
    summary=[]
    for group in ('16','16F','pilot'):
        groups=[r for r in rows if (r['origin'] if r['group']=='main' else 'pilot')==group]
        for s,b in sorted({(r['scale'],r['offset']) for r in groups}):
            subset=[r for r in groups if r['scale']==s and r['offset']==b]
            for k,v in subset[0].items():
                if k in ROWS[0] or k in ('scale','offset') or v=='': continue
                mean,lo,hi=interval(np.array([r[k] for r in subset]),False)
                summary.append(dict(group=group,scale=s,offset=b,metric=k,n=len(subset),mean=mean,lo=lo,hi=hi))
    write(dest/'diagnostic_summary.csv',summary)
    print(len(ROWS),'frozen systems',len(rows),'conditions by system',len(raw),'arrays verified')
