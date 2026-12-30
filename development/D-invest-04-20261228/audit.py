"""Saved-only cross-check. Does not import the producer or ask for new samples."""
import numpy as np
from pathlib import Path
import math,csv,json,hashlib
src=Path('../D-invest-03-20261228')
if not src.exists():src=Path('../revision')
for path,h in json.load(open('inputs.json')).items():assert hashlib.sha256((src/path).read_bytes()).hexdigest()==h
def close(a,b,tol=2e-11):
    np.testing.assert_allclose(a,b,rtol=0,atol=tol)
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def raw(s):return np.load('raw/'+s+'.npz',allow_pickle=False)
def check_moment(u,rel=False):
    qty=u['H'].astype(np.int64)
    J=u['jobs']
    assert np.array_equal(qty.sum((4,5)),u['P'].sum(3))
    total=65536 if qty.shape[1]==1 else 8192
    close(qty.sum((2,3,4,5)),total)
    close(qty[:,:,1].sum((2,3,4)),np.broadcast_to(J[:,1,None]*total,qty.shape[:2]))
    close(u['K'][:,0],J[:,2])
    if qty.shape[1]==3:close(u['K'][:,2],J[:,2])
    main=u['moments']
    if main.ndim==4:main=main[:,None]
    stats=np.zeros_like(main)
    for ix in [0,1]:
        y=200*np.arange(9)[None,None,None,:]-54*np.arange(1,9)[None,None,:,None]
        y=y+(2*ix-1)*np.rint(J[:,3]*200).astype(int)[:,None,None,None]
        for cls in [0,1]:
            if rel:
                plus=u['relabel'][:,None,ix].astype(np.int64)
                count=plus if cls else qty[:,:,ix]-plus
                assert np.min(count)>=0
            elif cls==ix:count=qty[:,:,ix]
            else:continue
            for power in range(3):
                stats[:,:,cls,:,power]+=(count*y[:,None]**power).sum((-1,-2))/(200**power)
    close(stats,u['relabeled_moments'][:,None] if rel else main,2e-10)
    if rel:close(stats[:,:,1,: ,0].sum(2),main[:,:,1,:,0].sum(2))
    return stats
def predict(z,name,par=None):
    n=z[:,:,:,0]
    means=z[:,:,:,1]/n
    prop=n[:,1]/n.sum(axis=1)
    w=prop.copy()
    if name=='strata':
        w[:]=n[:,1].sum(1)[:,None]/n.sum((1,2))[:,None]
    elif name!='pool':
        a,b,c,d=par
        for i in [0,1]:
            j=1-i
            x=np.array([2*prop[:,i]-1,2*prop[:,j]-1,
                (n[:,:,i]-n[:,:,j]).sum(1)/n.sum((1,2)),
                (means[:,1,i]-means[:,0,i])/.3,(means[:,1,j]-means[:,0,j])/.3])
            offset=(c.T@np.tanh(a.T@x+b[:,None]))[0]+d[0]
            odds=(n[:,1,i]/n[:,0,i])*np.exp(offset)
            w[:,i]=odds/(1+odds)
    return w,means[:,1]*w+means[:,0]*(1-w)
matrix={(r['seed'],r['method'],r['group']):r for r in read('summary')}
assert len(matrix)==150
flags=json.load(open('results/decision.json'))
for seed in ('11','23','37'):
    old=np.load(src/('raw/env'+seed+'.npz'))
    frozen=[r for r in csv.DictReader(open(src/'results/frozen.csv')) if r['seed']==seed]
    tr=raw('training'+seed);ex=raw('exam'+seed)
    assert tr['H'].shape==(1800,3,2,2,8,9) and ex['H'].shape==(864,1,2,2,8,9)
    train=check_moment(tr)
    primary=check_moment(ex)[:,0]
    re=check_moment(ex,True)[:,0]
    close(re.sum(1),primary.sum(1),5e-10)
    weights={}
    for i,tag in enumerate(['varied','same'],1):
        params=raw(tag+seed)
        weights[tag]=[params['param'+str(k)] for k in range(4)]
        close(params['history'][-1],np.concatenate([x.ravel() for x in weights[tag]]))
        assert np.isfinite(params['history']).all() and params['curve'].shape==(1201,2)
        for t,k in [('pool',0),(tag,-1)]:
            _,pred=predict(train[:,0],t,weights[tag])
            n,y,z=train[:,i].sum(1).transpose(2,0,1)
            close(((z-2*pred*y+pred**2*n).sum()/n.sum()),params['curve'][k,0])
    close(raw('same'+seed)['history'][0],raw('varied'+seed)['history'][0])
    w,q,k,d,rep=ex['jobs'].T
    target=np.array([float(frozen[int(t)]['gap']) for t in w])
    actualA=np.array([float(frozen[int(t)]['A']) for t in w])+d*(2*q-1)
    rows=read('tasks'+seed)
    assert len(rows)==4320
    stats={}
    for name in ('pool','same','varied','strata','shuffle'):
        v=raw(name+seed+'_profiles')
        weight,pred=predict(re if name=='shuffle' else primary,name,weights.get('varied' if name=='shuffle' else name))
        close(weight,v['weights']);close(pred,v['estimate'])
        est=pred[:,0]-pred[:,1]
        if name=='pool':pooled=est;start=weight
        z=np.zeros(864)
        for j in range(16):
            close(z,v['path'][:,j],2e-8)
            prob=(1+np.tanh((old['base']+z[:,None])/2))/2
            var=prob*(1-prob)
            grad=(var@old['train']-var.sum(1)*est)/np.maximum(.08,var.sum(1))
            z=np.clip(z-grad*(400/(j+2)),-45,45)
        close(z,v['path'][:,-1],2e-8)
        p=.5+.5*np.tanh((old['y']+z[:,None])/2)
        close(p,v['p'],2e-9)
        effect=old['test'][None,:]-target[:,None]
        close(v['cost'],actualA[:,None]+effect*p,2e-10)
        close(v['best'],actualA[:,None]+np.minimum(effect,0.))
        regret=(np.where(effect>0,p,1-p)*abs(effect)).mean(1)
        rr=[r for r in rows if r['method']==name]
        for field,a in [('truth',target),('estimate',est),('regret',regret)]:
            close([float(r[field]) for r in rr],a,2e-10)
        shift=est-pooled
        masks={'biased':k*d!=0,'under':k*d>0,'over':k*d<0,'clean':k*d==0,'no_link':(k==0)&(d!=0),
               'no_shift':(k!=0)&(d==0),'neither':(k==0)&(d==0)}
        for j in range(3):masks['biased_world'+str(j)]=(k*d!=0)&(w==j)
        for group,mask in masks.items():
            row=matrix[seed,name,group]
            a=abs(shift[mask])>.04
            b=(est[mask]-pooled[mask])*(target[mask]-pooled[mask])>0
            values=[mask.sum(),abs(est[mask]-target[mask]).mean(),regret[mask].mean(),a.mean(),(a&b).mean(),abs(start[mask]-weight[mask]).mean()]
            close([float(row[key]) for key in ('n','mae','regret','moved','directed','moved_weight')],values,2e-10)
            stats[name,group]=values
    _,a,b,*_=stats['varied','biased']
    _,x,y,*_=stats['pool','biased']
    checks=[stats['varied',g][4]>=.9 for g in ('under','over')]+[stats['varied','clean'][3]<=.05,
        a<.25*x,a<stats['same','biased'][1],a<stats['shuffle','biased'][1],b<y,b<stats['same','biased'][2],
        stats['varied','clean'][1]<=stats['pool','clean'][1]+.01,stats['varied','clean'][2]<=stats['pool','clean'][2]+.001]
    assert list(flags[seed].values())==checks+[all(checks)]
    print(seed,'training/held-out counts and moments, two final objectives, 4320 estimates, all 16 updates, 41 test prices, 10 decisions OK')
assert flags['all']==all(flags[s]['all'] for s in ['11','23','37'])
print('All decisions verified')
