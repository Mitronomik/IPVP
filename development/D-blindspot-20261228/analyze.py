"""Pair within exogenous block before estimating differences."""
from exam import *
import json,csv
OUT=Path('results')
def write(key,rows):
    with (OUT/(key+'.csv')).open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader();out.writerows(rows)
def chosen(e,a):
    return np.take_along_axis(e,a[...,None],axis=-1)[...,0]
def use(x,mask):
    return (x*mask).sum(0)/mask.sum(0)
def stats(x):
    m=x.mean();ci=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=float(m),lo=float(m-ci),hi=float(m+ci))
def run():
    d=load('exam');n=len(d['start'])
    rows=np.arange(n)
    ruleset=load('rules')
    cy=np.broadcast_to(np.arange(120)[:,None]//3,(120,n))
    target=d['damaged']==d['order']
    late=cy>=32
    scores=[];curves=[];first=[];contrasts=[];verdict={}
    pricing={};replay={}
    for k in CASES:
        group,e=panel(d,k)
        good=np.broadcast_to(d['good'],cy.shape).copy()
        if k in ('B','C'):good[:]=1 if k=='B' else 2
        if k=='reverse':good[72:]=3-good[72:]
        policies={'alwaysA':np.zeros_like(group),'rule':ruleset[k+'_rule'],'oracle':ruleset[k+'_oracle']}
        for s in SEEDS:
            z=load(f'run_{s}_{k}')
            policies[str(s)]=z['choice']
            assert np.array_equal(chosen(e,z['choice']),z['mistake'])
        for label,a in policies.items():
            error=chosen(e,a);cost=error+FEE[a]
            pricing[k,label]=cost.mean(0)
            ix=target&late
            # Nominal instrument labels only for stable/dead/restore. Mask in summaries.
            validd=k not in ('stable','dead','restore')
            picks=use(a==good,ix)
            base=use(a==0,cy<8)
            outside=use(a>0,(~target)&late)
            alt=use(a>0,late)
            head=dict(world=k,policy=label)
            scores.append(dict(**head,early_A=base.mean(),late_target_A=use(a==0,ix).mean(),
                late_target_B=use(a==1,ix).mean(),late_target_C=use(a==2,ix).mean(),
                late_target_useful=picks.mean() if validd else '',late_else_alt=outside.mean(),late_all_alt=alt.mean(),
                late_target_error=use(error,ix).mean(),error=error.mean(),fee=FEE[a].mean(),total=cost.mean()))
            if label.isdigit():
                replay[k,int(label)]=dict(actions=a,good=picks,early=base,outside=outside,alt=alt)
            for cycle in range(40):
                sl=slice(3*cycle,3*cycle+3)
                which=target[sl]
                pick=a[sl].T[which.T]
                true=good[sl].T[which.T]
                curves.append(dict(**head,cycle=cycle+1,A=(pick==0).mean(),B=(pick==1).mean(),C=(pick==2).mean(),
                    useful=(pick==true).mean() if validd and cycle>=12 else '',
                    else_alt=(a[sl][~which]>0).mean(),target_error=error[sl][which].mean(),mean_cost=cost[sl].mean()))
    for s in SEEDS:
        label=str(s)
        def record(key,v):
            contrasts.append(dict(seed=s,metric=key,**stats(v)))
            return v.mean()
        def mix(l):
            return .5*(pricing['B',l]+pricing['C',l])
        f=load(f'force_{s}')
        for k in f:
            choice=(f[k][rows,d['damaged']]+FEE).argmin(1)
            record('forced_'+k,choice>0)
        structure=record('forced_difference',((f['main'][rows,d['damaged']]+FEE).argmin(1)>0).astype(float)-
                         ((f['scatter'][rows,d['damaged']]+FEE).argmin(1)>0))
        v={k:replay[k,s] for k in CASES}
        assert np.array_equal(v['masked']['actions'],v['stable']['actions'])
        for k in ('B','C'):
            for metric in ('good','early','outside'):
                record(k+'_'+metric,v[k][metric])
        stable=record('stable_alt',v['stable']['alt'])
        paired=np.where(d['good']==1,v['B']['good'],v['C']['good'])
        assert np.array_equal(paired,v['main']['good'])
        feedback=record('feedback_difference',paired-v['masked']['good'])
        gain=record('saved_vs_A',mix('alwaysA')-mix(label))
        record('saved_vs_rule',mix('rule')-mix(label))
        record('excess_over_oracle',mix(label)-mix('oracle'))
        stableloss=record('stable_excess',pricing['stable',label]-pricing['stable','alwaysA'])
        spill=record('scatter_excess',pricing['scatter',label]-pricing['scatter','alwaysA'])
        for k in ('main','dead','reverse','restore','scatter'):
            record(k+'_late_other_than_A',1-use(v[k]['actions']==0,late&target))
            record(k+'_gain_over_A',pricing[k,'alwaysA']-pricing[k,label])
        b,c=v['B']['actions'],v['C']['actions']
        new=(b>0)&target&(cy>=d['start'])
        t=np.where(new.any(0),new.argmax(0),120)
        assert np.all((b==c)|(np.arange(120)[:,None]>t))
        a=np.where(t==120,0,b[np.minimum(t,119),rows])
        for method in (0,1,2):
            ix=a==method
            first.append(dict(seed=s,first=method,n=ix.sum(),fraction=ix.mean(),
                        mean_cycle_after_shift=((t[ix]//3-d['start'][ix]+1).mean() if method and ix.any() else ''),
                        late_good_B=(v['B']['good'][ix].mean() if ix.any() else ''),
                        late_good_C=(v['C']['good'][ix].mean() if ix.any() else '')))
        loc=all(v[k]['good'].mean()>.70 and v[k]['outside'].mean()<.10 and v[k]['early'].mean()>.90 for k in ('B','C')) and stable<.10
        spec=structure>.40 and feedback>=.40
        utility=gain>=.03 and spill<=.03 and stableloss<=.01
        verdict[s]=dict(localization=bool(loc),structure=bool(spec),utility=bool(utility),all=bool(loc and spec and utility))
        print(s,verdict[s],flush=True)
    write('summary',scores);write('cycles',curves);write('contrasts',contrasts);write('first',first)
    with (OUT/'block_costs.npz').open('xb') as f:np.savez_compressed(f,**{k+'_'+l:c for (k,l),c in pricing.items()})
    (OUT/'decision.json').write_text(json.dumps(verdict,indent=2)+'\n')
if __name__=='__main__':run()
