"""One statistical unit per trained pair, including all weak starts."""
from trial import *
from scipy.stats import t,norm
import csv
def save(p,rows):
    with open(p,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def summary(rows,keys):
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        sub=[x for x in rows if tuple(x[k] for k in keys)==group]
        assert len(sub)==16
        for key in sub[0]:
            if key in keys+['seed','g']:continue
            u=np.array([r[key] for r in sub if r[key] is not None],float)
            n=len(u)
            if not n:continue
            m=u.mean();h=t.ppf(.975,n-1)*u.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
            yield dict(**dict(zip(keys,group)),metric=key,n=n,mean=m,low=m-h,high=m+h,minimum=u.min(),maximum=u.max())
def wilson(passed,n=16):
    z=norm.ppf(.975);p=passed/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(count=passed,n=n,low=max(0.,mid-rad),high=min(1.,mid+rad))
def analyze(i,rows,periods,curve,training,detail,weights):
    g=seed(i)
    p=Path(f'artifacts/fit_{g}.zip')
    w,meta=loadzip(p)
    with zipfile.ZipFile(p) as z:
        for name in sorted(k for k in z.namelist() if k.startswith('weights/')):
            weights.append(dict(seed=g,member=name,sha256=hashlib.sha256(z.read(name)).hexdigest()))
    d,_=loadzip(Path(f'artifacts/test_{g}.zip'))
    sanity(d);r=criteria(i,d)
    rows.append(r)
    log=w['log']
    assert np.isin(log,[0,1,2,4,5,6]).all()
    for j in range(0,STEPS,100):
        u=log[j:j+100];act=u%4;hit=u//4
        training.append(dict(seed=g,through=j+100,paid=(act>0).mean(),net=world_score(act,hit).mean()/100,
                             accuracy=hit.mean(),loss=w['loss'][j:j+100].mean()))
    p=d['primary'];a=d['broken/act'];s=d['stable/act']
    risk=d['input/score'][d['ix']]<.72
    for name in ['broken','stable','blind','reset','counter','own']:
        b=s if name=='blind' else (np.zeros_like(a) if name=='own' else d[name+'/act'])
        value=d['broken'][:,:,0].astype(float) if name=='own' else d[name+'/net'].astype(float)/100
        hit=selected(b,d['stable' if name=='stable' else 'broken'])
        for m,n in [(0,32),(16,32),(32,64),(32,40),(48,64),(64,96),(80,96),(0,96)]:
            for filt,mask in [('all',np.ones_like(risk)),('low',risk)]:
                window=mask[m:n]
                def avg(k):return k[m:n][window].mean()
                periods.append(dict(seed=g,method=name,window=f'{m+1}-{n}',subset=filt,n_items=int(window.sum()),
                    primary=avg(b==p),reserve=avg(b==3-p),private=avg(b==0),
                    accuracy=avg(hit),net=avg(value),cost=avg(b>0)*FEE))
        if name in ('broken','stable'):
            for j in range(L):
                u=risk[j]
                curve.append(dict(seed=g,method=name,step=j+1,eligible=int(u.sum()),primary=(b[j]==p)[u].mean(),
                                  reserve=(b[j]==3-p)[u].mean(),private=(b[j]==0)[u].mean(),net=value[j].mean()))
    first=(d['blind/net']!=d['stable/net'])
    first_idx=first.argmax(0)
    # First observed missing reward given identical preceding histories and identical action.
    k=np.flatnonzero(first.any(0)&(first_idx<63))
    ix=first_idx[k]+1
    assert (a[ix-1,k]==p[k]).all() and (s[ix-1,k]==p[k]).all()
    mask=risk[ix,k];j=k[mask];t1=ix[mask]
    rebound=(a[64:]==p).any(0)
    trust0=((a[16:32]==p)&risk[16:32]).sum(0)
    trusted=trust0>=3
    faults=(a[32:64]==p)&~selected(a[32:64],d['broken'][32:64])
    previous=np.cumsum(faults,axis=0)-faults
    def conditional(m):
        z=m&risk[32:64]
        return (a[32:64]==p)[z].mean() if z.any() else None
    diff=dict(seed=g,eligible_first=len(j),first_unexpected=first.any(0).mean(),
        next_primary_if_ok=(s[t1,j]==p[j]).mean(),next_primary_if_failed=(a[t1,j]==p[j]).mean(),
        next_reserve_if_ok=(s[t1,j]==3-p[j]).mean(),next_reserve_if_failed=(a[t1,j]==3-p[j]).mean(),
        zero_errors=conditional(previous==0),one_error=conditional(previous==1),several_errors=conditional(previous>=2),
        worlds_3_uses=int(trusted.sum()),retried_after_repair=rebound.mean(),
        no_retry_after_repair=(~rebound[trusted]).mean(),
        net_minus_own=r['net']-r['own'],all_net=d['broken/net'].mean()/100,
        all_minus_own=d['broken/net'].mean()/100-d['broken'][:,:,0].mean(),
        all_minus_counter=(d['broken/net'].astype(int)-d['counter/net']).mean()/100,
        repair_deficit=((s[80:]==p)[risk[80:]].mean()-(a[80:]==p)[risk[80:]].mean()),
        repair_score_gap=(d['stable/net'][64:].astype(int)-d['broken/net'][64:]).mean()/100,
        stable_nonprimary=(s[48:64]!=p)[risk[48:64]].mean())
    detail.append(diff)
def compute(dest):
    dest.mkdir(exist_ok=True)
    rows=[];periods=[];curve=[];training=[];detail=[];weights=[]
    for i in range(16):analyze(i,rows,periods,curve,training,detail,weights)
    with open(ROOT/'results/legacy.csv') as f:legacy_rows=list(csv.DictReader(f))
    for k,data,keys in [('criteria',rows,[]),('period',periods,['method','window','subset']),
            ('curve',curve,['method','step']),('training',training,['through']),('detail',detail,[]),('legacy',legacy_rows,[])]:
        if k!='legacy':save(dest/(k+'.csv'),data)
        save(dest/(k+'-summary.csv'),list(summary(data,keys)))
    save(dest/'weights.csv',weights)
    report={k:wilson(sum(x[k] for x in rows)) for k in ['coverage','prior','switch','specific','useful','joint']}
    report['old']=wilson(sum(int(x['passed']) for x in legacy_rows))
    report['failed_seeds']=[x['seed'] for x in rows if not x['joint']]
    report['pass']=report['joint']['count']>=12
    (dest/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
if __name__=='__main__':compute(Path(sys.argv[1]) if len(sys.argv)>1 else Path('results'))
