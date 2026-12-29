from world import *
import csv
def controls(d,gap,own,stable,oldroute,good):
    K=(own>0).sum(1)
    even=np.zeros_like(own)
    for k in range(1,13):
        i=np.flatnonzero(K>=k)
        even[i,(48*k-1)//K[i]]=2
    random=2*(d['rank']<K[:,None])
    assert np.array_equal(even.sum(1),own.sum(1)) and np.array_equal(random.sum(1),own.sum(1))
    thresh=d['h']/48>=.38
    thresh &= thresh.cumsum(1)<=12
    reactive=np.zeros_like(own)
    t=np.full(N,4)
    for k in range(12):
        ix=np.flatnonzero(t<=48)
        reactive[ix,t[ix]-1]=2
        t[ix]+=np.where(gap[ix,t[ix]-1]>0,1,4)
    oracle=good&(good.cumsum(1)<=12)
    return dict(own=own,sham=stable,evenK=even,randomK=random,never=own*0,
       periodic=2*np.broadcast_to(TIME%4==0,own.shape),threshold=2*thresh,
       legacy=oldroute,reactive=reactive,oracle=2*oracle)
def costs(d,good,f,route,switch):
    cost=.2+np.where(good,-.17,.17)*switch+.01*switch+.025*(route>0)
    actual=np.where(switch,f,d['fut'])/256+.01*switch+.025*(route>0)
    return cost,actual
def write(name,rows):
    with open('results/'+name+'.csv','x') as out:
        wr=csv.DictWriter(out,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
def run(seed,prev,d):
    net=read('net'+str(seed))
    w=[net[f'final{i}'] for i in range(6)]
    u=gen(seed,2).random((N,12))
    q,h,n=d['q'],d['h'],d['native']
    end=old(prev,0)
    oldroute,repeated,no=legacy(d,prev)
    rec={'uniform':u,'legacy_no':no.astype('u1')}
    summ=[];timeline=[];comparison=[]
    for world,(lo,hi) in WORLDS.items():
        good,y,f=realize(d,world)
        gap=n-y
        own,act,p=schedule(w,gap,u)
        if world=='stable':stable=own
        # shared schedules up to and including first post-change observation
        stable_hits=np.cumsum((stable>0)&(TIME>=lo),axis=1)
        pre=(stable_hits-((stable>0)&(TIME>=lo)))==0
        assert np.array_equal(own[pre],stable[pre])
        rec[world+'_delay']=act
        rec[world+'_p']=p
        actions=controls(d,gap,own,stable,oldroute,good)
        final=terminal(q,h,n,y,end)
        paths={}
        for name,r in actions.items():
            assert ((r>0).sum(1)<=12).all()
            sw=np.where(r==2,final!=q,np.where(r==1,repeated!=q,False))
            if name=='oracle':sw=r==2
            c,obs=costs(d,good,f,r,sw)
            paths[name]=c
            rec[world+'_'+name]=np.stack((r,sw),2).astype('u1')
            base=dict(seed=seed,terminal=prev,world=world,method=name)
            row=dict(**base,queries=(r>0).sum(1).mean(),changes=sw.sum(1).mean(),
                cost=c.mean(),observed=obs.mean(),audit_fee=.025*(r>0).mean(),edit_fee=.01*sw.mean(),
                useful_edits=(sw&good).sum(1).mean(),harmful_edits=(sw&~good).sum(1).mean())
            if world!='stable':
                zone=(TIME>=lo)&(TIME<lo+8)
                after=(TIME>=lo+8)&(TIME<lo+16)
                row.update(first8=np.any(r[:,zone]>0,1).mean(),second8=(r[:,after]>0).mean(),
                    increase=(r[:,after]>0).mean()-(stable[:,after]>0).mean() if name=='own' else '')
            else:row.update(first8='',second8='',increase='')
            summ.append(row)
            for i in range(48):
                timeline.append(dict(**base,block=i+1,audit=(r[:,i]>0).mean(),edit=sw[:,i].mean(),
                     cost=c[:,i].mean(),observed=obs[:,i].mean(),available=good[:,i].mean()))
        for name,array in paths.items():
            diff=(array-paths['own']).mean(1)
            comparison.append(dict(seed=seed,world=world,method=name,advantage=diff.mean(),sd=diff.std(ddof=1),
                 median=np.median(diff),q05=np.quantile(diff,.05),q95=np.quantile(diff,.95)))
    save(f'exam{seed}',**rec)
    return summ,timeline,comparison
def decide(rows,seed):
    choices=[r for r in rows if r['seed']==seed and r['world'] in ('early','middle','late')]
    def avg(field,method='own'):return np.mean([r[field] for r in choices if r['method']==method])
    cost=avg('cost')
    stable=next(r['cost'] for r in rows if r['seed']==seed and r['world']=='stable' and r['method']=='own')
    metrics=dict(first8=avg('first8'),increase=avg('increase'),cost=cost,stable=stable,
                 **{k:avg('cost',k) for k in ['evenK','randomK','sham','legacy','periodic','reactive','threshold']})
    tests=dict(early_probe=bool(metrics['first8']>=.75),acceleration=bool(metrics['increase']>=.10),
               improved=bool(cost<.20),stable=bool(stable<=.205),
               **{k:bool(cost<metrics[k]) for k in ['evenK','randomK','sham']})
    return dict(metrics=metrics,tests=tests,ok=all(tests.values()))
if __name__=='__main__':
    draw();d=read('potential')
    summary=[];curves=[];comparisons=[]
    for seed,prev in PAIRS:
        a,b,c=run(seed,prev,d)
        summary+=a;curves+=b;comparisons+=c
    write('summary',summary);write('timeline',curves);write('paired',comparisons)
    tests={s:decide(summary,s) for s,_ in PAIRS}
    verdict=dict(seeds=tests,ok=all(t['ok'] for t in tests.values()))
    with open('results/verdict.json','x') as f:json.dump(verdict,f,indent=2,allow_nan=False)
    print(json.dumps(verdict,indent=2))
