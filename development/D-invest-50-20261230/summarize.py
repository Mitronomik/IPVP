"""Descriptive reductions over saved D50 observations, no additional model evaluation."""
from trials import *
def take(arr,**kw):
    return [r for r in arr if all(r[k]==str(v) for k,v in kw.items())]
def total(r,k):return sum(int(q[k]) for q in r)
def mean(r,k):return np.mean([float(q[k]) for q in r if q[k]!=''])
def count(g,k):return sum(round(float(r[k])*int(r['n'])) for r in g if r['n']!='0')
S,N,A,P,G=[rows(n) for n in ('support','natural','criteria','pairs','games')]
summary=[];pr=[];nr=[];tr=[];compare=[]
for a in ARMS:
    print(a)
    for K in KS:
        sub=take(S,arm=a,K=K);g=take(P,arm=a,K=K,kind='live',policy='X')
        n=total(sub,'exact')
        decoded=sum(round(float(r['probe_exact'])*int(r['exact'])) for r in sub if r['exact']!='0')
        fixed=take(P,arm=a,K=K,kind='fixed',policy='X')
        d=dict(arm=a,K=K,candidates=total(sub,'candidates'),exact=n,change=count(g,'change'),
            strict=count(g,'correct'),right0=count(g,'right0'),right1=count(g,'right1'),
            reverse0=count(g,'reverse0'),reverse1=count(g,'reverse1'),fixed_strict=count(fixed,'correct'),
            decoded=decoded,decoded_rate=decoded/n,probe_state=mean(sub,'probe_state'))
        print(d);pr.append(d)
        g=take(N,arm=a,step=5+K)
        d=dict(arm=a,step=5+K,pairs=total(g,'pairs'),hits=total(g,'hits'),reverse=total(g,'reverse'),supported=sum(r['status']!='INSUFFICIENT' for r in g))
        print(d);nr.append(d)
    for name in POL:
        g=take(G,arm=a,policy=name);v=[r for r in g if r['world'] in ('F','I')]
        assert len(v)==10
        rec=dict(arm=a,policy=name,stable=mean(v,'address'),**{m:mean(take(g,world=m),'address') for m in WORLDS},
            late_switch=mean([r for r in g if r['world'] in ('FI','IF')],'late'),reward=mean(v,'reward'))
        print(name,*(f'{100*x:.3f}' for x in list(rec.values())[2:]))
        summary.append(rec)
    for s in SEEDS:
        stats=read(f'mask{a}{s}')['stats']
        for b,row in enumerate(stats,1):tr.append(dict(arm=a,seed=s,b=b,**dict(zip(('reward','useH','disagree','pSecond','gradnorm'),row))))
        z=read(f'free{a}{s}')['game'][:,:,:,:2]
        op=np.where(z&4,z>>1&1,z&1)
        for k in (4,5,6):
            compare.append(dict(arm=a,seed=s,against=POL[k],different_actions=int((op[:,:,2]!=op[:,:,k]).sum()),total=op[:,:,2].size))
for name,d in zip(['summary','controlled_counts','natural_counts','training','agreement'],[summary,pr,nr,tr,compare]):write(name,d)
