"""B35 runner. Simulator, blocked transfer test and shadow comparisons."""
import csv, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from circuit import unit, build, execute
ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/'B-20261228-34'
sys.path.insert(0,str(ROOT.parent/'B-20261228-15/src'))
from apparatus import read,save,same

MODES='LPTFXM'
ROUTES=['learned','initial','shuffled','random','direct','forced','old','masked']
SIZES=np.array([512,2048,2048,2048])
PRICE=np.array([0.,.02,.02,.02])
CUBE=(2*((np.arange(64)[:,None]>>np.arange(6))&1)-1).astype(float)
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))

def legacy(x,y):
    # B34 basis/extract/alternatives. Balanced basis actions give scalar ridge.
    i,j=np.triu_indices(6)
    q=x[:,i]*x[:,j]
    q[:,i==j]=0
    params=[]
    for z in [x,q]:
        u,_,vt=np.linalg.svd((z.T@y)/(len(x)*1.14),full_matrices=False)
        params.append((u[:,0],vt[0]))
    def apply(t):
        v=t[:,i]*t[:,j]
        v[:,i==j]=0
        return np.stack([np.where((a@b>=0)[:,None],d,-d)
                         for a,(b,d) in zip([t,v],params)])
    return apply

def forecast(net,rates):
    z=(rates-.5)/.03
    return .5+.03*(np.tanh(z@net['w']+net['b'])@net['v']+net['c'])

def request(values):
    gain=values-PRICE
    return gain.argmax()==1 and gain[2:].max()<=gain[0]

def decide(net,probe,checks):
    rates=probe/SIZES
    masked=rates.copy()
    masked[1]=masked[0]
    a,b=forecast(net,np.stack([rates,masked]))
    fire=request(a)
    search=np.array([fire]*4+[request(rates),True,False,request(b)])
    # Last row of checks is the no-search branch with a copy of habit.
    check_rates=checks/SIZES
    values=forecast(net,check_rates)
    choices=[]
    for k,on in enumerate(search):
        row=(k if k<4 else 0) if on else 4
        gains=(check_rates[row] if k==4 else values[row])-PRICE
        if not on:
            gains[1]=-np.inf
        choices.append(gains.argmax())
    return dict(search=search,choice=np.array(choices,dtype='int8'),
                diagnosis=np.stack([a,b]),values=values)

def world(seed,rep):
    rng=np.random.default_rng([seed,rep,0])
    order=rng.permutation(64)
    axes=rng.permutation(6)
    w=unit(np.r_[0.,rng.normal(size=6)])
    a,b,c,d,e,f=CUBE[order][:,axes].T
    return order,axes,w,np.array([a,a*b,a*b*c,a*b*c*d,0*a,np.where(a>0,b*c*d,b*e*f)])

def episode(net,seed,rep,mode):
    order,axes,w,rules=world(seed,rep)
    x=CUBE[order[:48]]
    h=rules[mode]
    rng=np.random.default_rng([seed,rep,mode,1])
    counts=rng.binomial(512,.5+.048*h[:48,None]*w).astype('int16')
    y=counts/256.-1.
    old=legacy(x,y)
    habit=np.tile(np.eye(7)[0],(48,1))
    # IID draws of a uniform seen context integrate to a Bernoulli with its mean.
    def trial(candidates,draws):
        p=.5+.048*((candidates@w)*h[:48]).mean(-1)
        return np.sum(draws<p[...,None],axis=-1).astype('int16')
    def tape():
        return np.where(np.arange(2048)<SIZES[:,None],rng.random((4,2048)),1.)
    probe=trial(np.stack([habit,unit(y),*old(x)]),tape())
    # Always compute shadow proposals for paired controls. The trigger sees only probe.
    fitted=build(x,y,np.random.default_rng([seed,rep,mode,2]))
    signs=execute(x,fitted['code'])
    proposals=signs[:,:,None]*fitted['action'][:,None,:]
    check_tape=tape()
    checks=np.stack([trial(np.stack([habit,p,*old(x)]),check_tape)
                     for p in [*proposals,habit]])
    decision=decide(net,probe,checks)
    # No hidden combination is passed to the learner before decisions are frozen.
    all_signs=execute(CUBE[order],fitted['code'])
    new=all_signs[:,48:,None]*fitted['action'][:,None,:]
    actions=np.stack([habit[:16],*new,*old(CUBE[order[48:]])])
    probabilities=.5+.048*(actions@w)*h[48:]
    exam=(rng.random((16,64))<probabilities[:,:,None]).sum(-1).astype('int16')
    return dict(order=order,axes=axes,w=w,counts=counts,probe=probe,checks=checks,
                probabilities=probabilities,exam=exam,**fitted,**decision)

def run(job):
    row,replay=job
    seed=int(row['seed'])
    parent=PREV/('artifacts/choice_'+row['parent']+'.zip')
    _,data=read(parent)
    net={k:data['true_'+k] for k in ('w','b','v','c')}
    records=[episode(net,seed,r,m) for r in range(8) for m in range(6)]
    arrays={k:np.stack([v[k] for v in records]) for k in records[0]}
    meta=dict(row=row,modes=MODES,routes=ROUTES,order='repeat then mode',version=1)
    dest=ROOT/f'artifacts/circuit_{seed}.zip'
    if replay:
        m,a=read(dest)
        assert m==meta
        same(a,arrays)
    else:
        save(dest,meta,arrays)
    return ('REPLAY EXACT' if replay else 'SAVED')+f' {seed} 48 episodes {len(arrays)} arrays'

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay')
    with ProcessPoolExecutor(max_workers=int(sys.argv[2])) as pool:
        for report in pool.map(run,[(row,sys.argv[1]=='replay') for row in COHORT]):
            print(report,flush=True)
