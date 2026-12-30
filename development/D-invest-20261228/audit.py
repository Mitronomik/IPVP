"""Independent replay of exam expectations. No simulation draws or weight fitting.
Use backward evaluation of fixed policies and separate sums of recorded occupancies.
"""
import numpy as np
from pathlib import Path
import csv,json,math
from functools import lru_cache
def raw(k):
    with np.load(Path('raw')/(k+'.npz')) as z:return dict(z)
def read(k):return list(csv.DictReader(open(Path('results')/(k+'.csv'))))
def check(a,b):
    np.testing.assert_allclose(a,b,rtol=0.,atol=2e-12)
def roots(pi,st,cfg,sham=False):
    a,r,steady=cfg.T
    loss=np.where(steady==1,np.array([[.10],[.50]]),.3)
    seen=.3 if sham else loss
    val={};options={}
    for i,(h,w,f) in enumerate(st):
        if h>1:
            same=val[h-1,w,f]
            win=val[h-1,w+1,f]
            fail=val[h-1,w,f+1]
            A=a+same
            B=loss+(1-r)*same+r*(win+seen*(fail-win))
        else:
            A=np.broadcast_to(a,loss.shape)
            B=loss
        val[h,w,f]=A+pi[:,i]*(B-A)
        if w==0 and f==0:options[h]=(A,B,val[h,w,f])
    return options
def check_mass(z,H,pi,st,cfg,opt):
    a,r,c=cfg.T
    k=0
    q=np.where(c==1,np.array([[.1],[.5]]),.3)
    totals=np.zeros_like(q);num=np.zeros_like(q)
    for h in range(H,0,-1):
        ids=np.where((st[:,0]==h)&(st[:,1]+st[:,2]<=H-h))[0]
        chunk=z[:,:,k:k+len(ids)]
        k+=len(ids)
        assert np.min(chunk)>=0
        check(chunk.sum(2),np.ones_like(q))
        use=(chunk*pi[:,ids]).sum(2)
        totals+=a+use*(q-a)
        num+=use
    assert k==z.shape[2]
    check(totals,opt[H][2])
    return num.mean(0)
def check_main(pi,st,settings,loc,reference,records):
    p=pi[loc]
    modes={'first_A':0,'first_B':1,'free':2,'sham':2}
    for mode,col in modes.items():
        expect=roots(p[None],st,settings[loc:loc+1],mode=='sham')[8][col]
        rows=[r for r in records if r['mode']==mode]
        assert len(rows)==8
        vals=np.array([[float(r[key]) for r in rows] for key in ('risk_if_good','risk_if_bad')])
        check(vals.sum(1),expect[:,0]);check(reference[mode],expect.mean())
        check(vals.mean(0).cumsum(),[float(r['cumulative']) for r in rows])
        if mode=='sham':
            check([float(r['prob_if_good']) for r in rows],[float(r['prob_if_bad']) for r in rows])
def audit():
    g=raw('grid')
    st,cfg,v=g['states'],g['settings'],g['optimal']
    lookup={(h,w,f):i for i,(h,w,f) in enumerate(st)}
    assert len(lookup)==220 and len(cfg)==490
    loc,=np.flatnonzero((cfg==[.27,1,1]).all(1))
    main={(r['agent'],r['seed']):{k:float(v) for k,v in r.items() if k not in ('agent','seed')} for r in read('primary')}
    steps=read('steps');verdict=json.loads(Path('results/decision.json').read_text())
    for s in ('11','23','37'):
        saved={}
        for name in ('full','short'):
            z=raw(name+'_'+s)
            assert z['curve'].shape==(1200,2)
            assert np.isfinite(z['curve']).all()
            assert np.array_equal(z['initial_0'],raw('full_'+s)['initial_0'])
            readout=raw('policy_'+name+'_'+s)
            pi=readout['policy']
            # Reconstruct independently, by scenario.
            for j,(a,r,c) in enumerate(cfg):
                y=np.column_stack([np.full(len(st),10*a-3),(st[:,0]-1)/8,
                         np.full(len(st),r),np.full(len(st),c),np.log(1.+st[:,1:])])
                for i in [0,2,4]:
                    y=y.dot(z['final_'+str(i)])+z['final_'+str(i+1)]
                    if i<4:y=np.tanh(y)
                check(pi[j],np.exp(-np.logaddexp(0.,-y[:,0])))
            opt=roots(pi,st,cfg)
            saved[name]=(pi,opt)
            rows=read('grid_'+name+'_'+s)
            mass={}
            for part in range(4):mass.update(raw(f'occupancy_{name}_{s}_{part}'))
            for H in range(1,11):
                ix=lookup[H,0,0]
                r=[x for x in rows if int(x['H'])==H]
                check([[float(x[k]) for k in ('a','r','stable')] for x in r],cfg)
                check([float(x['first_B']) for x in r],pi[:,ix])
                check([float(x['total']) for x in r],opt[H][2].mean(0))
                check([float(x['regret']) for x in r],opt[H][2].mean(0)-v[:,ix].min(1))
                num=check_mass(mass['h'+str(H)],H,pi,st,cfg,opt)
                check(num,[float(x['uses']) for x in r])
            check_main(pi,st,cfg,loc,main[name,s],[r for r in steps if r['agent']==name and r['seed']==s])
            print(s,name,'policy reconstruction, 4900 risk totals, saved mass, forced starts and sham OK',flush=True)
        p,o=saved['full'];ps,os=saved['short']
        i=lookup[8,0,0]
        hide,=np.flatnonzero((cfg==[.27,0,1]).all(1))
        reset,=np.flatnonzero((cfg==[.27,1,0]).all(1))
        select=p[loc,i]>=.8 and max(p[loc,lookup[1,0,0]],p[hide,i],p[reset,i],ps[loc,i])<=.2
        a,b,free=[x[:,loc].mean() for x in o[8]]
        feedback=p[loc,lookup[7,1,0]]-p[loc,lookup[7,0,1]]>=.4 and main['full',s]['sham']-free>=.1
        pays=.03*p[loc,i]>=.02 and min(2.16,os[8][2][:,loc].mean())-free>=.10 and b<a
        assert list(verdict[s].values())==[select,feedback,pays,select and feedback and pays]
        print(s,'criteria OK')
if __name__=='__main__':audit()
