"""Prespecified paired comparisons. Fraction denominators are blocks or target visits."""
from exam import *
import csv,json
OUT=Path('results')
def write(name,rows):
    with open(OUT/(name+'.csv'),'w') as f:
        dest=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        dest.writeheader()
        dest.writerows(rows)
def histories():
    st,ix,kids=graph()
    rows=[];passes={}
    for s in (*SEEDS,'known'):
        q=plan(prediction(st,s),kids)
        assert np.array_equal(load(f'plan_{s}')['sha'],[digest(x) for x in q])
        passed=True
        for familiar in (0,1):
            for win in range(5):
                state=[0]*4
                state[2*familiar:2*familiar+2]=[win,4-win]
                i=ix[tuple(state)]
                choices=[]
                for h,v in enumerate(q,1):
                    a=v[i].argmin()
                    rows.append(dict(seed=s,familiar='BC'[familiar],wins=win,horizon=h,B=v[i,0],C=v[i,1],
                                     chosen='BC'[a],untried=int(a!=familiar)))
                    choices.append(a!=familiar)
                if win==3:passed=passed and not choices[0] and choices[7]
                if win==4:passed=passed and not choices[7]
        passes[s]=bool(passed)
    write('probe',rows)
    return passes
def interval(v):
    m=v.mean();ci=1.96*v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=float(m),lo=float(m-ci),hi=float(m+ci))
def run():
    probe=histories()
    d=load('exam')
    rule=load('rules')
    target=d['order']==d['damaged']
    n=target.shape[1];r=np.arange(n)
    cycle=np.arange(120)[:,None]//3
    available=target&(cycle>=d['start'])
    late=target&(cycle>=32)
    rows=[];curves=[];records=[];contrasts=[];verdict={}
    metrics={};paths={};block={}
    def contrast(s,p,label,v):
        stat=interval(v)
        contrasts.append(dict(seed=s,policy=p,metric=label,**stat))
        return stat['mean']
    for k in WORLDS:
        group,e=env(d,k)
        has=k not in ('stable','dead')
        good=np.ones_like(group)*(1 if k[0]=='B' else 2)
        if k in ('BC','CB'):good[72:]=3-good[72:]
        agents=[('control','rule',rule[k]),('control','constant',np.zeros_like(group))]
        for s in SEEDS:
            z=load(f'run_{s}_{k}')
            for p in POLICIES+(('masked',) if k in ('B','C') else ()):
                proposed,a,m,f=decode(z[p])
                assert np.array_equal(m,np.take_along_axis(e,a[...,None],axis=-1)[...,0])
                assert np.array_equal(a==0,proposed==0)
                agents.append((s,p,a))
        for s,p,a in agents:
            key=(s,p,k)
            paths[key]=a
            m=np.take_along_axis(e,a[...,None],axis=-1)[...,0]
            cost=m+model.FEE[a]
            loss=cost.mean(0)
            use=(a==good)&target
            hit=(use&late).sum(0)/8
            missing=~(use&available).any(0)
            metrics[key]=dict(hit=hit,miss=missing.astype(float),loss=loss)
            stem=dict(seed=s,policy=p,world=k)
            block[f'{s}_{p}_{k}']=np.column_stack([loss,hit,missing]) if has else loss[:,None]
            rows.append(dict(**stem,late_useful=hit.mean() if has else '',miss=missing.mean() if has else '',
               late_A=(a[late]==0).mean(),late_B=(a[late]==1).mean(),late_C=(a[late]==2).mean(),
               early_A=(a[:24]==0).mean(),other_alt=(a[~target]!=0).mean(),error=m.mean(),
               price=model.FEE[a].mean(),loss=loss.mean()))
            if k in ('B','C'):
                started=available&(a!=0)
                first=started.argmax(0)
                wrong=started.any(0)&(a[first,r]!=good[first,r])
                ever=use&available
                seen=ever.any(0)
                new=ever.argmax(0)
                delay=(new//3-first//3)[wrong&seen]
                records.append(dict(**stem,no_attempt=int((~started.any(0)).sum()),wrong_first=int(wrong.sum()),
                          reached_after_wrong=int((wrong&seen).sum()),missed_after_wrong=int((wrong&~seen).sum()),
                          mean_wait_if_reached=delay.mean() if len(delay) else '',
                          missed_despite_three_errors=int((missing&((m*started).sum(0)>=3)).sum())))
            for t in range(40):
                sl=slice(3*t,3*t+3)
                choices=a[sl][target[sl]]
                curves.append(dict(**stem,cycle=t+1,A=(choices==0).mean(),B=(choices==1).mean(),C=(choices==2).mean(),
                    useful=use[sl].sum(0).mean() if has and t>=12 else '',error=m[sl][target[sl]].mean(),
                    loss=cost[sl].mean()))
    for s in SEEDS:
        def score(p,k,name):
            return metrics[('control' if p in ('rule','constant') else s,p,k)][name]
        def avg(p,name):
            return .5*(score(p,'B',name)+score(p,'C',name))
        tests={}
        for p in (*POLICIES,'masked'):
            hb,hc=[score(p,k,'hit') for k in 'BC']
            mb,mc=[score(p,k,'miss') for k in 'BC']
            diff=contrast(s,p,'late_C_minus_B',hc-hb)
            contrast(s,p,'miss_B_minus_C',mb-mc)
            contrast(s,p,'paired_loss',avg(p,'loss'))
            contrast(s,p,'late_hit',avg(p,'hit'))
            contrast(s,p,'late_useful_both_worlds_within_block',np.minimum(hb,hc))
            for k in 'BC':
                contrast(s,p,k+'_hit',score(p,k,'hit'))
                contrast(s,p,k+'_miss',score(p,k,'miss'))
            tests[p]=bool(min(hb.mean(),hc.mean())>.70 and abs(diff)<.05 and max(mb.mean(),mc.mean())<.05)
            b,c=[paths[s,p,k] for k in 'BC']
            contrast(s,p,'matched_action_under_swap',((np.where(b,3-b,0)==c)&late).sum(0)/8)
        gain={}
        for p in ('native','h1','coin','rule','constant'):
            gain[p]=contrast(s,'h8','saved_vs_'+p,avg(p,'loss')-avg('h8','loss'))
        gap=contrast(s,'h8','feedback_effect',avg('h8','hit')-avg('masked','hit'))
        excess=contrast(s,'h8','stable_excess',score('h8','stable','loss')-score('native','stable','loss'))
        explore=probe[s] and gap>=.2
        utility=min(gain['native'],gain['coin'])>=.005 and excess<=.005
        verdict[s]=dict(native=tests['native'],h1_descriptive=tests['h1'],balanced_hits_and_coverage=tests['h8'],
                   probe=probe[s],explore=explore,utility=utility,overall=tests['h8'] and explore and utility)
        print(s,verdict[s],flush=True)
    for name,obj in [('summary',rows),('curves',curves),('coverage',records),('contrasts',contrasts)]:
        write(name,obj)
    with (OUT/'blocks.npz').open('xb') as f:np.savez_compressed(f,**block)
    (OUT/'decision.json').write_text(json.dumps(verdict,indent=2)+'\n')
if __name__=='__main__':run()
