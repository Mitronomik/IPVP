"""Descriptive cross-seed tables, no fitting or change to the primary computation."""
from score49 import *
check()
pair,groups,games,blocks,ret=[rows(n) for n in ('paired','groups','games','blocks','returns')]
def take(rows,**kw):
    return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def mean(rows,k):
    return np.mean([float(r[k]) for r in rows])
def total(rows,k):return sum(int(r[k]) for r in rows)
def series(a,s,pol):
    sel=take(blocks,arm=a,seed=s,policy=pol)
    return sum(np.array([int(r['hit']) for r in take(sel,world=w)]) for w in ('F','I'))/(12*256*2)
summary=[];support=[];contrasts=[];returns=[];stages=[]
for a in ARMS:
    print(a)
    for r in ROUTER:
        g=take(pair,arm=a,router=r)
        sel=('flip','soft','second','H0','H1','O_both','H_both','bal_both','bal_OH','bal_HO')
        print(r,*(f'{100*mean(g,k):.2f}' for k in sel))
        for s in SEEDS:
            sub=take(groups,arm=a,seed=s,router=r)
            ok=[v for v in sub if v['balanced']!='']
            n=total(sub,'nO')+total(sub,'nH')
            n2=total(ok,'nO')+total(ok,'nH')
            q,=take(g,seed=s)
            assert n==int(q['nO'])+int(q['nH'])
            support.append(dict(arm=a,seed=s,router=r,all_keys=len(sub),two_sided=len(ok),all_events=n,eligible=n2,coverage=n2/n,
                                matched=mean(ok,'balanced') if len(ok) else '',min_cell=min((min(int(t['nO']),int(t['nH'])) for t in ok),default='')))
    for p in NAMES:
        sub=take(games,arm=a,policy=p)
        stable=[t for t in sub if t['world'] in ('F','I')]
        other=[t for t in sub if t['world'] in ('FI','IF')]
        assert len(stable)==len(other)==10
        wx={w:mean(take(sub,world=w),'address') for w in WORLDS}
        row=dict(arm=a,policy=p,stable=mean(stable,'address'),**wx,late_switch=mean(other,'late'),reward=mean(stable,'reward'),both=mean(stable,'both'))
        print(p,*(f'{100*x:.3f}' for x in list(row.values())[2:]))
        summary.append(row)
        if p!='Xr':
            for s in SEEDS:
                change=series(a,s,'Xr')-series(a,s,p)
                contrasts.append(dict(arm=a,seed=s,vs=p,mean=change.mean(),better=(change>0).sum(),worse=(change<0).sum(),ties=(change==0).sum(),
                                  **{f'b{b}':v for b,v in zip(BLOCKS49,change)}))
    for p in ('O','H','G0','Gr','X0','X1','Xr','Zr'):
        for w,evt in itertools.product('AB',('revert','protect')):
            z=take(ret,arm=a,policy=p,world=w,event=evt)
            n=total(z,'n');y=total(z,'chooseA')
            returns.append(dict(arm=a,policy=p,world=w,event=evt,n=n,chooseA=y,rateA=y/n if n else ''))
    for s in SEEDS:
        logs=read(f'mix{a}{s}')
        for k,r in enumerate(('X','Z')):
            for b in TRAIN:
                stages.append(dict(arm=a,seed=s,router=r,b=b,**dict(zip(('reward','chooseH','disagree','pSecond','gradient'),logs['stats'][b-1,k]))))
        stable=[t for t in take(games,arm=a,policy='Xr',seed=s) if t['world'] in ('F','I')]
        print('own',s,total(stable,'flip'),total(stable,'disagree'),total(stable,'H'),mean(stable,'both'))
    for p in ('G0','Gr','H','W','Zr'):
        vals=take(contrasts,arm=a,vs=p)
        print('Xr vs',p,'mean pp',100*mean(vals,'mean'),'seeds+',sum(t['mean']>0 for t in vals),'blocks+',total(vals,'better'),'blocks-',total(vals,'worse'))
for name,table in zip(('summary','matched','differences','return_counts','training'),(summary,support,contrasts,returns,stages)):write(name,table)
