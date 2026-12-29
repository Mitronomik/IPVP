"""Evaluator only. True probabilities never enter the learner."""
import csv,sys
from pathlib import Path
import numpy as np
from scipy.stats import t
from run36 import ROOT,COHORT,ROUTES,NAMES,LOCK,COST,env,circuit,read

OUT=Path(sys.argv[1]) if __name__=='__main__' and len(sys.argv)>1 else ROOT/'results'
OUT.mkdir(exist_ok=True,parents=True)
def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})

def interval(a):
    mean=np.mean(a)
    err=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a))
    return mean,mean-err,mean+err

def wilson(k,n):
    z=1.959963984540054
    c=(k+z*z/2)/(n+z*z)
    d=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return k/n,max(0.,c-d),min(1.,c+d)

def account(a):
    mode=np.tile(list(env.MODES),16)
    test=slice(LOCK,None)
    old=a['old'][test]
    choices=a['choices'][test]
    p=a['prob'][test].mean(-1)
    prob=np.take_along_axis(p,choices,axis=1)
    obs=a['later'][test].sum(-1)/4096.
    price=.02*(choices!=0)
    net=prob-.5-price-[0.,COST]
    realized=obs-.5-price-[0.,COST]
    x=env.CUBE
    high=np.stack([x[:,mask].prod(1) for mask in x>0 if mask.sum()>2])
    bits=circuit.execute(x,a['code'][test])
    energy=((bits@high.T/64)**2).sum(1)
    success=((choices[:,1]==1)&(p[:,1]>.52)&(p[:,2:].max(1)<=.52)&(energy>.01))
    target=np.isin(mode,['T','F'])
    def mix(y,s):
        return y[:,0]+s*(y[:,1]-y[:,0])
    records=[]
    for j,policy in enumerate(ROUTES):
        s=a['starts'][:,j]
        delta=s-old
        u=mix(net,s)
        rec=dict(policy=policy,starts=s.sum(),extra=delta.sum(),hits=s@(success&target),
                 rescued=delta@(success&target),missed=(1-s)@(success&target),
                 extra_X=delta@(mode=='X'),adopt_X=mix((choices!=0).astype(float),s)@(mode=='X'),
                 extra_M=delta@(mode=='M'),hits_M=s@(success&(mode=='M')),
                 extra_LP=delta@np.isin(mode,['L','P']),
                 helped=delta@(net[:,1]>net[:,0]),hurt=delta@(net[:,1]<net[:,0]),
                 net=u.mean(),observed=mix(realized,s).mean(),free=u.mean()+COST*s.mean(),
                 double=u.mean()-COST*s.mean(),**{k:u[mode==k].mean() for k in env.MODES})
        records.append(rec)
    return mode,old,choices,net,realized,success,records

def main():
    systems,policies,episodes,audits=[],[],[],[]
    for row in COHORT:
        group='pilot' if row['group']=='pilot' else row['origin']
        seed=int(row['seed'])
        key=dict(group=group,seed=seed)
        meta,a=read(ROOT/f'artifacts/refusal_{seed}.zip')
        assert meta['row']==row and meta['policies']==ROUTES
        mode,old,choice,net,actual,success,recs=account(a)
        policies.extend([{**key,**r} for r in recs])
        r={d['policy']:d for d in recs}
        learned=r['audit']
        requirements=dict(gate=a['model_adopt'][0],hits=learned['rescued']>=3,
                      net=learned['net']>r['old']['net'],targeting=learned['net']>r['random']['net'],
                      noise=learned['extra_X']<=2)
        systems.append(dict(**key,adopt=int(requirements['gate']),old_hits=r['old']['hits'],
                   possible=r['always']['rescued'],rescued=learned['rescued'],
                   extra=learned['extra'],extra_X=learned['extra_X'],
                   **{'minus_'+k:learned['net']-v['net'] for k,v in r.items() if k!='audit'},
                   failed=' '.join(k for k,v in requirements.items() if not v),passed=int(all(requirements.values()))))
        ids=a['audited']
        for k,name in enumerate(NAMES):
            audits.append(dict(**key,model=name,train_refused=(~a['old'][:192]).sum(),
                   train_reviewed=np.sum((ids<192)&~a['old'][ids]),
                   gate_refused=(~a['old'][192:LOCK]).sum(),gate_reviewed=np.sum((ids>=192)&~a['old'][ids]),
                   gate_changed=a['model_changes'][k],sum_observed=a['model_evidence'][k],
                   adopt=int(a['model_adopt'][k]),paired_trials=8192*len(ids)))
        for j,m in enumerate(mode):
            i=j+LOCK
            episodes.append(dict(**key,rep=j//6+1,mode=m,old=int(old[j]),new=int(a['starts'][j,1]),
                 predicted=a['prediction'][j,0],stop=choice[j,0],go=choice[j,1],hit_if_go=int(success[j]),
                 stop_net=net[j,0],go_net=net[j,1],gain=net[j,1]-net[j,0],
                 observed_gain=actual[j,1]-actual[j,0],table=a['probe'][i,1],
                 **{name:a['starts'][j,k] for k,name in enumerate(ROUTES) if k>1}))
    write('systems',systems)
    write('policies',policies)
    write('episodes',episodes)
    write('audits',audits)
    summary,tests=[],[]
    for g in ['16','16F','pilot']:
        lines=[s for s in systems if s['group']==g]
        n=len(lines)
        def add(label,stats):
            mean,lo,hi=stats
            tests.append(dict(group=g,metric=label,n=n,mean=mean,lower=lo,upper=hi))
        add('pass',wilson(sum(s['passed'] for s in lines),n))
        allp={k:[p for p in policies if p['group']==g and p['policy']==k] for k in ROUTES}
        for k,sub in allp.items():
            assert len(sub)==n
            keys=list(sub[0])[3:]
            mean_keys=keys[keys.index('net'):]
            summary.append(dict(group=g,policy=k,systems=n,
                  **{field:(np.mean if field in mean_keys else np.sum)([r[field] for r in sub]) for field in keys}))
            if k!='audit':
                for field in ['net','observed','hits','free','double']:
                    add(field+'_minus_'+k,interval([a[field]-b[field] for a,b in zip(allp['audit'],sub)]))
    write('summary',summary)
    write('intervals',tests)

if __name__=='__main__':
    main()
