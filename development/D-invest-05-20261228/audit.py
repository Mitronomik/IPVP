"""Recalculate the evaluation using saved records only. No imports from experiment."""
import math, csv, json, hashlib
from pathlib import Path
import numpy as np
prior=Path('../D-invest-04-20261228')
if not prior.exists(): prior=Path('../metacritic')
for file,digest in json.load(open('inputs.json')).items():
    assert hashlib.sha256((prior/file).read_bytes()).hexdigest()==digest
def read(name):
    with np.load('raw/'+name+'.npz') as f:return dict(f)
def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-13)
def infer(net,x):
    for layer in (0,2,4):
        x=np.einsum('...i,ij->...j',x,net['final'+str(layer)])+net['final'+str(layer+1)]
        if layer!=4:x=np.tanh(x)
    return x.argmax(-1)
def mass(z):
    return .5+.5*np.vectorize(math.erf,otypes=[float])(z/math.sqrt(2))
summaries=list(csv.DictReader(open('results/summary.csv')))
assert len(summaries)==24
for s in ('11','23','37'):
    t=read('exam'+s)
    with np.load(prior/f'raw/exam{s}.npz') as orig:
        assert np.array_equal(t['jobs'],orig['jobs'])
        m=orig['moments']
    freq=m[...,0]/m[...,0].sum((1,2),keepdims=True)
    mean=m[...,1]/m[...,0]
    b=(freq*mean).sum(1)/freq.sum(1)
    records=list(csv.DictReader(open(prior/f'results/tasks{s}.csv')))
    g0,g1=[np.array([float(r['estimate']) for r in records if r['method']==method]) for method in ('pool','varied')]
    same(g0,t['g0']);same(g1,t['g1'])
    true=np.zeros((864,2))
    loc=np.zeros((864,2,4))
    for world in [0,1]:
        for r in [0,1]:
            for a in [0,1]:
                y=mean[:,:,a] if world==1 or a==r else b[:,a,None]
                v=(freq[:,:,r]*y).sum(1)
                true[:,world]+=(1-2*a)*v
                loc[:,world,2*r+a]=v/freq[:,:,r].sum(1)-b[:,a]
    same(true,t['truth']);same(loc,t['mu'])
    loss=np.stack([(true-g0[:,None])**2,(true-g1[:,None])**2+.0006,true*0+.005],-1)
    same(loss,t['loss'])
    start=read('start'+s);end=read('end'+s)
    for k,(a,b,cost) in enumerate(((.04,.45,.0005),(.45,.04,.0005),(.45,.45,.0005),(.04,.04,.009)),1):
        u=read(f'branches{s}_{k}')
        same(u['offer'],[a,b,cost])
        gap=(g1-g0)*5
        col=np.ones(864)
        act=infer(start,np.c_[gap,col*math.log(10*a),col*math.log(10*b),col*cost*200])
        assert np.array_equal(act,u['act'])
        routes=np.zeros((864,2,7,3));routes[:,:,:3]=np.eye(3)
        best=[loss.mean(1)]
        for q,sigma in enumerate((a,a,b,b)):
            edges=(np.arange(24)-11.5)/25
            prob=np.diff(mass((np.r_[-np.inf,edges,np.inf]-loc[:,:,q,None])/sigma),axis=2)
            same(prob,u['p'][:,:,q])
            x=np.stack(np.broadcast_arrays(gap[:,None],2*(q//2)-1,2*(q%2)-1,
                       math.log(10*sigma),np.arange(-12,13)/5),axis=-1)
            dec=infer(end,x)
            assert np.array_equal(dec,u['dec'][:,q])
            for j in range(3):routes[:,:,q+3,j]=np.sum(prob*(dec[:,None]==j),axis=2)
            best.append(((prob.transpose(0,2,1)@loss)*.5).min(2).sum(1)[:,None]+cost)
        same(np.column_stack(best),u['bayes_risk'])
        same(np.column_stack(best).min(1),u['optimal'])
        same(routes,u['routes'])
        ix=np.arange(864)
        own=routes[ix,:,act]
        for tag,out,fee in [('own',own,(act>=3)*cost),('random',routes[:,:,3:].mean(2),col*cost),
                     ('sham',(own+own[:,::-1])/2,(act>=3)*cost),
                     ('replay',routes[ix,:,np.choose(act,[0,1,2,3,3,6,6])],(act>=3)*cost)]:
            same(out,u[tag]);same((out*loss).sum(2)+fee[:,None],u[tag+'_cost'])
        detail=np.genfromtxt(f'results/pairs{s}_{k}.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
        assert np.array_equal(detail['choice'],act)
        same(detail['own_cost'],u['own_cost'].mean(1))
        same(detail['nocheck'],loss.mean(1).min(1))
        core=(t['jobs'][:,2]!=0)&(t['jobs'][:,3]!=0)
        assert np.array_equal(detail['core'],core)
        for group,mask in [('core',core),('control',~core)]:
            (row,)=[x for x in summaries if x['group']==group and x['offer']==str(k) and x['seed']==s]
            for key in detail.dtype.names:
                if key in row:same(detail[key][mask].mean(),float(row[key]))
            z=own[mask]
            m=(act[mask]>=3).mean()
            success=z[:,0,0].mean()
            hit=z[:,1,1].mean()
            if group=='control':ok=success>=.90 and m<=.1
            elif k in (3,4):ok=z[:,:,2].mean()>=.8 and (k==3 or m<=.05)
            else:
                risk=u['own_cost'][mask].mean()
                drop=(success+hit)/2-u['sham'][mask,0,:2].sum(1).mean()/2
                ok=((act[mask]==k+3).mean()>=.9 and success>=.85 and hit>=.85 and
                    risk<loss[mask].mean(1).min(1).mean() and risk<u['random_cost'][mask].mean() and drop>=.25)
            assert int(row['ok'])==int(ok)==int(not row['violations'])
        print(s,k,'all 864 pairs checked')
print('Evaluation reproduced. Conjunction =', all(int(row['ok']) for row in summaries))
