from world import *
import csv
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def run(s,prev,end,d):
    w=params(read(f'actor{s}'));pred=params(read(f'predict{s}'))
    legacy=old(prev);terminal_w=old(end,True)
    u=gen(s,3).random((N,12))
    save(f'uniform{s}',u=u)
    summ=[];timeline=[];pairs=[];costs={};long={}
    ref=reference()
    for world,(lo,hi) in WORLDS.items():
        good,b,f=realize(d,world)
        gap=d['a']-b
        own,act,p=schedule(w,pred,gap,u)
        d07,act07,p07=schedule(legacy,None,gap,u,True)
        choices=controls(d,gap,own,d07,good)
        forecast=forecasts(pred,gap,own)
        fixed=forecasts(pred,gap,choices['periodic'])
        z=gap>0
        terminal_edit=terminal(d['q'],d['h'],d['a'],b,terminal_w)!=d['q']
        rec={'delay':act,'delay07':act07,'probs':p,'probs07':p07,'prediction':forecast,
             'fixed_prediction':fixed,'target':z,'terminal_change':terminal_edit}
        if world.startswith('long'):long[lo]=(own,forecast,fixed,z)
        elif hi<48:
            sustained,fp,fx,zp=long[lo]
            choices['sham']=sustained
            for r,t in ((sustained,own),(fp,forecast),(fx,fixed)):
                assert np.array_equal(r[:,:hi+1],t[:,:hi+1])
            for i,j in [(0,4),(4,8),(0,8)]:
                sl=slice(hi+i,hi+j)
                mean=lambda a:a[:,sl].mean()
                both=lambda a,b:(mean(a)+mean(b))/2
                pairs.append(dict(seed=s,world=world,onset=lo,duration=hi-lo+1,first=hi+i+1,last=hi+j,
                    window=f'{i+1}-{j}',continuing=mean(fp),temporary=mean(forecast),
                    difference=mean(fp)-mean(forecast),fixed_difference=mean(fx)-mean(fixed),
                    brier=both((fp-zp)**2,(forecast-z)**2),calendar=both((ref-zp)**2,(ref-z)**2),
                    fixed_brier=both((fx-zp)**2,(fixed-z)**2),
                    continuing_checks=mean(sustained),temporary_checks=mean(own),
                    check_difference=mean(sustained)-mean(own),remaining=(12-own[:,:hi].sum(1)).mean(),
                    exhausted=(own[:,:hi].sum(1)==12).mean(),
                    first4probe=own[:,hi:hi+4].any(1).mean()))
        costs[world]={}
        for name,query in choices.items():
            assert (query.sum(1)<=12).all()
            change=query if name=='oracle' else query&terminal_edit
            c,obs=cost(d,good,f,query,change)
            costs[world][name]=c.mean()
            rec['route_'+name]=np.stack((query,change),2)
            summ.append(dict(seed=s,world=world,method=name,queries=query.sum(1).mean(),
                changes=change.sum(1).mean(),useful=(change&good).sum(1).mean(),
                harmful=(change&~good).sum(1).mean(),cost=c.mean(),observed=obs.mean()))
        for i in range(48):
            timeline.append(dict(seed=s,world=world,block=i+1,high=int(lo<=i+1<=hi),target=z[:,i].mean(),
                 prediction=forecast[:,i].mean(),fixed_prediction=fixed[:,i].mean(),
                 brier=((forecast[:,i]-z[:,i])**2).mean(),used=own[:,:i].sum(1).mean(),
                 **{k:r[:,i].mean() if (r:=choices.get(k)) is not None else '' for k in
                    ('own','reactive','D07','sham','evenK','randomK','periodic')}))
        save(f'exam{s}_{world}',**rec)
    use=[r for r in pairs if r['world']!='stress' and r['window']=='5-8']
    assert len(use)==6
    m={k:float(np.mean([r[k] for r in use])) for k in ('difference','brier','calendar','check_difference','fixed_difference','fixed_brier')}
    for key,prefix in [('temporary','t'),('sustained','long')]:
        m[key]={method:float(np.mean([v[method] for name,v in costs.items() if name.startswith(prefix)]))
                for method in costs['t9_6' if prefix=='t' else 'long9']}
    m['stable']=float(costs['stable']['own'])
    short=m['temporary'];persistent=m['sustained']
    tests=dict(predict=m['difference']>=.10,brier=m['brier']<m['calendar'],adapt=m['check_difference']>=.10,
        stable=m['stable']<=.205,persistent_reactive=persistent['own']<persistent['reactive'],
        **{'short_'+key:short['own']<short[key] for key in ('sham','D07','reactive','evenK','randomK')})
    return summ,timeline,pairs,dict(metrics=m,tests=tests,ok=all(tests.values()))
if __name__=='__main__':
    draw();d=read('potential')
    summary=[];curves=[];comparisons=[];tests={}
    for s,prev,end in PAIRS:
        a,b,c,t=run(s,prev,end,d)
        summary+=a;curves+=b;comparisons+=c;tests[s]=t
    write('summary',summary);write('timeline',curves);write('pairs',comparisons)
    verdict=dict(reference=reference(),seeds=tests,ok=all(t['ok'] for t in tests.values()))
    with open('results/verdict.json','x') as f:json.dump(verdict,f,indent=2,allow_nan=False)
    print(json.dumps(verdict,indent=2))
