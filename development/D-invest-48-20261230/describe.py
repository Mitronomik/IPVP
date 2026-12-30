"""Post-result tables, without additional fitting or threshold changes."""
from score import *
check()
def mean(arr,k):return float(np.mean([float(r[k]) for r in arr]))
def sub(arr,**where):
    return [r for r in arr if all(r[k]==str(v) for k,v in where.items())]
A,T,E,R,B=map(rows,['criteria','games','evidence','returns','blocks'])
summary=[];incidents=[];diff=[];reach=[];trend=[]
for arm in ARMS:
    aa=sub(A,arm=arm)
    print(arm,'I O,H,balanced,control',*[round(mean(aa,k)*100,3) for k in ('chooseO','chooseH','balanced','control')])
    for p in POL:
        t=sub(T,arm=arm,policy=p)
        qs={w:mean(sub(t,world=w),'address') for w in WORLDS}
        stable=[r for r in t if r['world'] in ('F','I')]
        assert len(stable)==10 and {r["world"] for r in stable}=={"F","I"}
        data=dict(arm=arm,policy=p,stable=(qs['F']+qs['I'])/2,**qs,
                  after_switch=mean([r for r in t if r['world'] in ('FI','IF')],'late'),
                  disagree=mean(stable,'disagree'),both=mean(stable,'both_visited'),reward=mean(stable,'reward'))
        summary.append(data)
        print(p,*(f'{100*v:.2f}' for v in list(data.values())[2:]))
    for p in 'OHGY':
        for side,evt in [('A','revert'),('B','revert'),('B','protect'),('A','protect')]:
            z=sub(R,arm=arm,policy=p,world=side,event=evt)
            n=sum(int(r['n']) for r in z);h=sum(int(r['chooseA']) for r in z)
            incidents.append(dict(arm=arm,policy=p,world=side,event=evt,n=n,chooseA=h,rateA=h/n))
            if evt=='revert' or side=='B':print(p,side,evt,h,n,round(100*h/n,3))
    for s in SEEDS:
        z=read(f'exam{arm}{s}')['game']
        o,l,g,op,w=decode(z[:,:,:,0:2])
        conflict=o[:,:,2]!=l[:,:,2];sel=g[:,:,2]
        both=(conflict&(sel==0)).any(1)&(conflict&(sel==1)).any(1)
        item=dict(arm=arm,seed=s,disagree=conflict.mean(),useH=avg(sel,conflict),both=both.mean(),
                  different_W=(op[:,:,2]!=op[:,:,6]).mean(),different_H=(op[:,:,2]!=op[:,:,1]).mean())
        reach.append(item)
        stats=read(f'router{arm}{s}')['stats']
        for k,name in enumerate(('G','Y')):
            for b in TRAIN:
                trend.append(dict(arm=arm,seed=s,policy=name,b=b,**dict(zip(('reward','chooseH','disagree','pH','gradnorm'),stats[b-1,k]))))
        for p in 'OHYRSWP':
            def hits(v):
                return np.array([int(r['hit']) for r in sub(B,arm=arm,seed=s,policy=v) if r['world'] in ('F','I')]).reshape(2,12)
            gap=(hits('G')-hits(p)).sum(0)/6144
            diff.append(dict(arm=arm,seed=s,vs=p,mean=gap.mean(),better=(gap>0).sum(),worse=(gap<0).sum(),ties=(gap==0).sum(),
                             **{f'b{b}':v for b,v in zip(TEST,gap)}))
    print('block comparisons',[(p,sum(r['better'] for r in sub(diff,arm=arm,vs=p)),sum(r['worse'] for r in sub(diff,arm=arm,vs=p))) for p in 'OHYW'])
for name,data in zip(['summary','return_counts','differences','usage','training'],[summary,incidents,diff,reach,trend]):
    if not Path(f"results/{name}.csv").exists():write(name,data)
    else:assert rows(name)==[{k:str(v) for k,v in r.items()} for r in data]
