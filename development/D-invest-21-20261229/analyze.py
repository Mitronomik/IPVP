"""Read-only scoring of frozen choices. Exact values and paired arithmetic."""
from duel import *
PRICE=Q(1,200)
def outcome(z,p,d,n,k,s,b,J):
    stem=f'b{n}_{k}_'
    x=split(p,n,k,s);old=split(p,n,k,s,True)
    y={key[len(stem+str(s)+'_'):]:v for key,v in d.items() if key.startswith(stem+str(s)+'_')}
    ids=z[f'ids{n}_{k}'].reshape(-1,k)
    plus=z[f'plus{n}_{k}'].ravel()
    target=np.repeat(z[f'target{n}_{k}'],2)
    result=[]
    for i,group in enumerate(ids):
        l=[Q(0)]+[J[v] for v in group]
        a=int(x['chall'][i]);u=int(plus[i]);t=int(target[i]);q=int(x['ask'][i])
        assert all(v<0 for j,v in enumerate(l) if j not in (0,t)) and (l[t]>0)==bool(u)
        ask=dict(N=q,D20=int(old['ask'][i]),zero=0,immediate=0,always=1,classic=1,sum=q,repeat=q)
        r=dict(n=n,k=k,block=b,pair=i//2,side=i%2,seed=s,plus=u,slot=t,slot_ID=group[t-1],slot_J=l[t],
               candidate=a,candidate_ID=group[a-1],candidate_J=l[a],nominated=int(a==t),asked=q,
               test_slot=int(a==t and q),pred0=x['pred'][i,0],pred_active=x['pred'][i,a],gain=x['gain'][i],
               post0=y['post'][i,0] if q else '',post_active=y['post'][i,1] if q else '',
               rescue=int(u and q and y['immediate'][i]==0 and y['N'][i]==t and y['repeat'][i]==0),
               switch=int(y['N'][i]!=y['immediate'][i]),help=int(l[y['N'][i]]>l[y['immediate'][i]]),
               harm=int(l[y['N'][i]]<l[y['immediate'][i]]))
        for pol in POL:
            pick=int(y[pol][i])
            r.update({pol+'_pick':pick,pol+'_ask':ask[pol],pol+'_gross':l[pick],pol+'_net':l[pick]-ask[pol]*PRICE,
                     pol+'_correct':int(pick==(t if u else 0)),pol+'_negative':int(l[pick]<0)})
        result.append(r)
    return result
def avg(x):
    return sum(x,Q(0))/len(x)
def clean(r):
    return {k:(float(v) if isinstance(v,Q) else v) for k,v in r.items()}
def stats(rr,pol):
    p=[r for r in rr if r['plus']];m=[r for r in rr if not r['plus']]
    assert len(p)==len(m)
    def rate(a,k):return avg([r[k] for r in a])
    return dict(correct_minus=rate(m,pol+'_correct'),correct_plus=rate(p,pol+'_correct'),
        double=avg([a[pol+'_correct']*b[pol+'_correct'] for a,b in zip(m,p,strict=True)]),
        active_plus=avg([int(a[pol+'_pick']!=0) for a in p]),loss_plus=rate(p,pol+'_negative'),
        query_minus=rate(m,pol+'_ask'),query_plus=rate(p,pol+'_ask'),net_minus=rate(m,pol+'_net'),
        net_plus=rate(p,pol+'_net'),gross=rate(rr,pol+'_gross'),net=rate(rr,pol+'_net'))
def contrasts(rr,z):
    def effect(k):return avg([(a['plus']*2-1)*2*a[k] for a in rr])
    return dict(safe=z['N']['correct_minus']-Q(1,2),find=z['N']['correct_plus']-Q(1,2),
        targeted_request=effect('test_slot'),vs_zero=z['N']['net'],vs_classic=z['N']['net']-z['classic']['net'],
        vs_immediate=z['N']['net']-z['immediate']['net'],vs_repeat=z['N']['net']-z['repeat']['net'],
        extra_nomination=effect('nominated'),extra_any_request=effect('asked'))
def main():
    out=[];summary=[];byblock=[];checks=[];counts=[];byseed=[];blocks=[]
    for b in BLOCK:
        z,p,d=[read(t+str(b)) for t in ['bank','plan','duel']]
        J=[x[0] for x in values(b)]
        for n in NOBS:
            for k in SIZES:
                rr=[]
                for s in SEEDS:rr.extend(outcome(z,p,d,n,k,s,b,J))
                out.extend(rr)
                stats0={pol:stats(rr,pol) for pol in POL}
                blocks.append(dict(n=n,k=k,block=b,pairs=len(rr)//10,**contrasts(rr,stats0)))
                for pol,v in stats0.items():byblock.append(dict(n=n,k=k,block=b,policy=pol,**v))
    for n in NOBS:
        for k in SIZES:
            rr=[a for a in out if a['n']==n and a['k']==k]
            for s in [*SEEDS,'all']:
                sub=[r for r in rr if s=='all' or r['seed']==s]
                for pol in POL:
                    if s=='all':
                        z=[a for a in byblock if a['n']==n and a['k']==k and a['policy']==pol]
                    else:z=[stats([a for a in sub if a['block']==b],pol) for b in BLOCK]
                    v={key:avg([x[key] for x in z]) for key in z[0] if key not in ('n','k','policy','block')}
                    (summary if s=='all' else byseed).append(dict(n=n,k=k,seed=s,policy=pol,**v))
                for u in (0,1):
                    a=[r for r in sub if r['plus']==u]
                    keys=['nominated','asked','test_slot','rescue','switch','help','harm','N_correct','N_negative','immediate_correct','D20_correct']
                    counts.append(dict(n=n,k=k,seed=s,plus=u,decisions=len(a),**{key:sum(r[key] for r in a) for key in keys},
                        rescue_groups=len({(r['block'],r['pair']) for r in a if r['rescue']})))
            z=[a for a in blocks if a['n']==n and a['k']==k]
            for key in list(z[0])[4:]:
                v=[a[key] for a in z];w=sum(a>0 for a in v)
                main=(n,k)==(10,5) and not key.startswith('extra')
                checks.append(dict(n=n,k=k,contrast=key,win=w,tie=sum(a==0 for a in v),mean=avg(v),
                    registered=(w>=10 and avg(v)>0) if main else 'descriptive'))
    for name,val in zip(['policies','seeds','counts','blocks','block_policy','criteria'],[summary,byseed,counts,blocks,byblock,checks]):
        write(name,[clean(x) for x in val])
    import csv
    for n in NOBS:
        for k in SIZES:
            rr=[a for a in out if a['n']==n and a['k']==k]
            with gzip.open(f'results/decisions_{n}_{k}.csv.gz','xt') as f:
                w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader()
                w.writerows(clean(a) for a in rr)
    print('Checks',len(checks),'decision records',len(out))
if __name__=='__main__':main()
