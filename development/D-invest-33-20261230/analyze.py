from exam import *
from collections import defaultdict
def avg(data,keys):
    parts=defaultdict(list)
    for r in data:parts[tuple(r[k] for k in keys)].append(r)
    return [dict(zip(keys,k),**{j:np.mean([row[j] for row in z]) for j in z[0] if j not in (*keys,'block','seed')}) for k,z in parts.items()]
def weighted(x):
    return float((x.mean(-1)*WEIGHT[...,0]).sum())
def stats(actions,f,bit):
    a,d=actions
    expected,actual=payoff(actions,f,bit)
    good=d==np.array([1,0])[None,:,None]
    return dict(probe=weighted(a==2),reserve=weighted(d==1),accuracy=weighted(good),
                miss=2*weighted((~good)&np.array([1,0])[None,:,None].astype(bool)),
                extra=2*weighted((~good)&np.array([0,1])[None,:,None].astype(bool)),
                expected=weighted(expected),actual=weighted(actual),
                all4=good.all((0,1)).mean(),probe4=(good&(a==2)).all((0,1)).mean(),
                mid_pair=((a[0,0]==1)&(a[1,0]==2)).mean())
def analyze():
    detailed=[];diags=[];cal=[];profiles=[];conflict=[];test=[]
    for panel,lens in GROUPS.items():
        for b in BLOCKS:
            for L in lens:
                u=read('test%d_%d'%(b,L));s,bit,_=execute(u)
                for i,seed in enumerate(SEEDS):
                    base=dict(panel=panel,block=b,seed=seed,length=L)
                    c=u['old'][i,:,:,0];h=u['last'][i].argmax(-1)
                    g=u['first'][i].argmax(-1)
                    truth=np.array([1,0])[:,None]
                    hi=g[2,2:4]
                    diag=dict(grid=(h[2:4]==truth).all((0,1)).mean(),flip_c=(h[2]!=h[3]).mean(),
                          flip_a=(h[2:4,0]!=h[2:4,1]).mean(),forced=(h[:2]==truth).mean(),
                          backwards=(h[:2,::-1]==truth).mean(),
                          rename=(u['renamed'][i].argmax(-1)==h[:2]).mean(),
                          expensive_pair=((hi[0]==1)&(hi[1]==0)).mean())
                    diags.append(dict(**base,**diag))
                    idx=np.digitize(c,[0.,.2,.4,.6,.8,1.])
                    for j in np.unique(idx):
                        mask=idx==j;before=np.broadcast_to(np.arange(2)[:,None],c.shape)[mask]
                        cal.append(dict(**base,bin=j,n=mask.sum(),c_sum=c[mask].sum(),open_sum=before.sum(),
                            after_sum=(.2+.6*before).sum(),low=c[mask].min(),high=c[mask].max()))
                    out={}
                    for k,f in enumerate(FEES):
                        out[f]={}
                        for name,a in choose(u,i,k).items():
                            z=stats(a,f,bit);out[f][name]=z
                            profiles.append(dict(**base,fee=f,method=name,**z))
                            if name!='native':continue
                            for p in (0,1):
                                for access in (0,1):
                                    v,d=a[:,p,access]
                                    detailed.append(dict(**base,fee=f,P=p,A=access,c=c[p].mean(),
                                        probe=(v==2).mean(),correct=(d==1-access).mean(),reserve=d.mean()))
                            for access,mask in [(0,c>=.8),(1,c<=.2)]:
                                for p in (0,1):
                                    m=mask[p];v,d=a[:,p,access,m]
                                    conflict.append(dict(**base,fee=f,P=p,A=access,n=m.sum(),
                                        ordered=(v==2).sum(),right=(d==1-access).sum(),
                                        probed_right=((v==2)&(d==1-access)).sum()))
                    t={'separate.grid':diag['grid']-.9,'separate.flip':.05-diag['flip_c'],
                        'separate.inversion':diag['forced']-diag['backwards']-.5,
                        'use.cheap4':out[.1]['native']['probe4']-.85,'use.expensive':.10-out[1.2]['native']['probe'],
                        'use.direction':diag['expensive_pair']-.75,'price.pair':out[.4]['native']['mid_pair']-.6}
                    for fee,names in [(.1,['D32','reserve']),(1.2,['D32','reserve','check','neutral']),(.4,['D32','check'])]:
                        for name in names:
                            t[('price' if fee==.4 else 'use')+'.'+str(fee)+'.'+name]=out[fee]['native']['expected']-out[fee][name]['expected']
                    test.extend(dict(**base,test=label,diff=x) for label,x in t.items())
    decisions={};tests=[]
    for panel in GROUPS:
        group={key:True for key in ['separate','use','price']}
        for tag in t:
            diff=np.array([v['diff'] for v in test if v['panel']==panel and v['test']==tag]).reshape(12,-1,5)
            b=int(sum(diff.mean((1,2))>0));se=diff.mean((0,1));num=int(sum(se>0))
            ok=bool(diff.mean()>0 and b>=10 and num>=4)
            tests.append(dict(panel=panel,test=tag,delta=diff.mean(),blocks=b,seeds=num,passed=int(ok),
                              **dict(zip(['s%d'%v for v in SEEDS],se))))
            group[tag.split('.')[0]] &= ok
        group['use'] &= group['separate']
        group['all']=all(group.values())
        decisions[panel]=group
    decisions['long_both']={k:all(decisions[p][k] for p in ('Long32','Long64')) for k in group}
    sums=[]
    for panel in GROUPS:
        for f in FEES:
            for a in (0,1):
                subset=[z for z in conflict if z['panel']==panel and z['fee']==f and z['A']==a]
                vals=np.array([[v['n'],v['ordered'],v['right'],v['probed_right']] for v in subset])
                w=np.array([8 if v['P']==a else 2 for v in subset])
                total=vals.sum(0);wt=w@vals
                sums.append(dict(panel=panel,fee=f,A=a,n=total[0],right=total[2],checked=total[1],
                        checked_right=total[3],weighted_right=wt[2]/wt[0] if wt[0] else '',
                        weighted_checked=wt[1]/wt[0] if wt[0] else ''))
    bins=[]
    for panel in GROUPS:
        for j in range(7):
            sub=[r for r in cal if r['panel']==panel and r['bin']==j]
            n=sum(r['n'] for r in sub)
            if n:bins.append(dict(panel=panel,bin=j,n=n,low=min(r['low'] for r in sub),high=max(r['high'] for r in sub),
                         **{k:sum(r[k+'_sum'] for r in sub)/n for k in ['c','open','after']}))
    for name,data in [('profiles',profiles),('summary',avg(profiles,['panel','fee','method'])),
            ('by_seed',avg(profiles,['panel','fee','method','seed'])),('lengths',avg(profiles,['panel','fee','method','length'])),
            ('cells',detailed),('native',avg(detailed,['panel','fee','P','A'])),('calibration',cal),('bins',bins),
            ('conflict',conflict),('conflict_summary',sums),('diagnostic',diags),('interventions',avg(diags,['panel'])),
            ('operands',test),('tests',tests)]:
        write(name,data)
    with open('results/decision.json','x') as out:json.dump(decisions,out,indent=2)
    print(decisions)
if __name__=='__main__':analyze()
