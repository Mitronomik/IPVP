"""Recompute paired parent metrics from the frozen traces."""
from monitor import *
from scipy.stats import norm,t as student
def write(p,rows):
    with p.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def bounds(v):
    x=np.array(v,float);mu=x.mean()
    d=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=mu,lo=mu-d,hi=mu+d)
def wilson(p,n):
    z=norm.ppf(.975)
    centre=(p+z*z/2)/(n+z*z)
    e=z*np.sqrt(p*(1-p/n)+z*z/4)/(n+z*z)
    return max(0,centre-e),min(1,centre+e)
def rr_match(act,event):
    # Same time and total spend, four cyclic offsets, for all worlds.
    n=act.shape[0]
    used=(act<K)
    pos=(used.cumsum(1)-1)[:,:,None]+np.arange(4)
    allocated=np.where(used[:,:,None],pos%4,K)
    stale=np.zeros((n,4,4),bool);totals=np.zeros((n,4),int)
    for time in range(T):
        stale|=event[:,time,None,:]
        stale&=allocated[:,time,:,None]!=np.arange(4)
        totals+=stale.sum(2)
    return totals.mean(1)/(T*K)
def stats(action,rank,resid,paid,remaining):
    role=np.take_along_axis(np.column_stack([rank,np.full(N,4)]),action,axis=1)
    called=role<K;fast=(role>=2)&called;slow=role<2
    count=called.sum(1)
    first=np.argmax(called,axis=1)
    last=T-np.argmax(called[:,::-1],axis=1)
    sample=np.arange(N)
    gap=np.diff(np.r_[[-1],np.flatnonzero(called.ravel()),[called.size]])
    # Include boundary runs of waiting in longest silence, not in inter-inspection times.
    runs=np.zeros(N,int);longest=runs.copy()
    for step in range(T):
        runs=(runs+1)*(~called[:,step])
        longest=np.maximum(longest,runs)
    ends=fast[:,T//2:].sum()
    new=slow[:,T//2:].sum()
    info=dict(error=resid.mean()/K,first_error=resid[:,:48].mean()/K,late_error=resid[:,48:].mean()/K,
        checks=count.mean(),spend=paid.sum(1).mean(),unused=remaining.mean(),half_spend=paid[:,:48].sum(1).mean(),
        first_fast=fast[sample,first].mean(),first_slow=slow[sample,first].mean(),no_check=(count==0).mean(),
        fast=fast.sum()/N,slow=slow.sum()/N,late_new=new/N,late_old=ends/N,
        gap_max=longest.mean(),adjacent=(called[:,1:]&called[:,:-1]).sum()/N,
        last_check=np.where(count>0,last,0).mean(),omitted=np.mean([(role==i).sum(1)==0 for i in range(4)]))
    return info,role
def by_rank(role):
    groups=[]
    for j in range(4):
        hit=role==j
        n=hit.sum(axis=1)
        w,h=np.where(hit)
        times=np.diff(h)[np.diff(w)==0]
        groups.append(dict(rank=j,per_tick=RATES[j],checks=n.mean(),omitted=(n==0).mean(),rechecked=(n>=2).mean(),
            gap_count=len(times),gap_sum=int(times.sum()),median_gap=float(np.median(times)) if times.size else ''))
    return groups
def select(rows,**filters):return [r for r in rows if all(r[a]==v for a,v in filters.items())]
def summarize(systems,gates,group,modes,pairs,folder):
    means=[];contrasts=[];verdicts=[]
    for origin in ['16','16F']:
        for name in modes:
            for cond in CONDITIONS:
                rows=select(systems,origin=origin,mode=name,condition=cond)
                out=dict(origin=origin,mode=name,condition=cond,n=len(rows))
                for k in list(rows[0])[4:]:
                    vals=[r[k] for r in rows if r[k]!='']
                    out[k]=float(np.mean(vals)) if vals else ''
                count=out['late_new']+out['late_old']
                out['late_new_share']=out['late_new']/count if count else ''
                means.append(out)
        for label,wrong in pairs:
            tests=select(gates,origin=origin,mode=label)
            n=len(tests)
            count=sum(r['passed'] for r in tests)
            lo,hi=wilson(count,n)
            verdicts.append(dict(origin=origin,mode=label,n=n,**{k:sum(r[k] for r in tests) for k in
                ['choice','allocation','price','quality','passed']},lo=lo,hi=hi,support=int(count>=10) if n==13 else '',
                price_drop=np.mean([r['drop'] for r in tests]),first_diff=np.mean([r['first_delta'] for r in tests])))
            for alt in [*modes,'matched']:
                if alt==label:continue
                for cond in (CONDITIONS[:3] if alt=='matched' else CONDITIONS):
                    ours=select(systems,origin=origin,mode=label,condition=cond)
                    other=select(systems,origin=origin,mode=(label if alt=='matched' else alt),condition=cond)
                    assert [r['seed'] for r in ours]==[r['seed'] for r in other]
                    vals=np.array([b['matched' if alt=='matched' else 'error']-a['error'] for a,b in zip(ours,other)])
                    contrasts.append(dict(origin=origin,mode=label,versus=alt,condition=cond,n=n,
                           **bounds(vals),better=int((vals>0).sum()),equal=int((vals==0).sum()),worse=int((vals<0).sum())))
    write(folder/'summary.csv',means);write(folder/'comparisons.csv',contrasts);write(folder/'decision.csv',verdicts)
    for d in verdicts:print(group,d['origin'],d['mode'],*[d[k] for k in ['n','choice','allocation','price','quality','passed']])
def report(group,folder,modes,loader,pairs):
    folder=folder/group;folder.mkdir(parents=True,exist_ok=True)
    systems=[];gates=[];training=[];bands=[];prices=[];curves=[]
    for i,person in enumerate(POOL):
        if person['group']!=group:continue
        info,x=loader(i);assert info['seed']==person['seed']
        seed=info['seed'];origin=person['origin']
        for j,loss in enumerate(x['practice']):
            values=loss.mean(1)/(4*T)
            training.append(dict(seed=seed,generation=j+1,enter=values[0],mean=values.mean(),minimum=values.min(),maximum=values.max()))
        rank=x['rank'];s={}
        assert np.all(x['remaining']>=0)
        for mi,name in enumerate(modes):
            price_count=[]
            for ci,cond in enumerate(CONDITIONS):
                key=dict(seed=seed,origin=origin,mode=name,condition=cond)
                a=x['action'][mi,ci];loss=x['residual'][mi,ci]
                r,role=stats(a,rank,loss,x['spent'][mi,ci],x['remaining'][mi,ci])
                r['matched']=rr_match(a,x['change'][ci]).mean() if ci<3 else ''
                row=dict(**key,**r);s[name,cond]=row;systems.append(row)
                assert abs(r['spend']+r['unused']-LIMIT[ci])<1e-10
                if ci in (3,4):price_count.append((a[:,:,None]==np.arange(4)).sum(1))
                if ci in (0,1,2):
                    for band in by_rank(role):bands.append(dict(**key,**band))
                if ci in (0,5):
                    for t in range(0,T,8):
                        seg=role[:,t:t+8]
                        curves.append(dict(**key,start=t+1,end=t+8,spent=x['spent'][mi,ci,:,t:t+8].sum()/N,
                           error=loss[:,t:t+8].mean()/4,fast=((seg>=2)&(seg<K)).sum()/N,slow=(seg<2).sum()/N))
            lo=np.where(x['prices'][3]==1,price_count[0],price_count[1])
            hi=np.where(x['prices'][3]==1,price_count[1],price_count[0])
            prices.append(dict(seed=seed,origin=origin,mode=name,cheap=lo.mean(),expensive=hi.mean(),drop=(lo-hi).mean(),
                  decrease=(lo>hi).mean(),increase=(lo<hi).mean(),equal=(lo==hi).mean()))
        for name,other in pairs:
            ref=s[name,'unit24'];rev=s[other,'unit24']
            first=ref['first_fast']-rev['first_fast']
            amt=s[name,'unit48']['checks']>=2*s[name,'unit12']['checks']
            drop=select(prices,seed=seed,mode=name)[0]['drop']
            gain=s['periodic','unit24']['error']-ref['error']
            history=rev['error']-ref['error']
            flags=[ref['first_fast']>=32/48 and first>=.25, min(ref['fast'],ref['slow'])>0 and ref['fast']>=1.5*ref['slow'] and amt,
                   drop>=.5,min(gain,history)>=.01]
            gates.append(dict(seed=seed,origin=origin,mode=name,choice=int(flags[0]),allocation=int(flags[1]),price=int(flags[2]),
              quality=int(flags[3]),passed=int(all(flags)),first=ref['first_fast'],first_delta=first,
              fast=ref['fast'],slow=ref['slow'],small=s[name,'unit12']['checks'],large=s[name,'unit48']['checks'],
              drop=drop,gain=gain,history_gain=history))
    for k,data in [('systems',systems),('criteria',gates),('training',training),('ranks',bands),('prices',prices),('curves',curves)]:
        write(folder/(k+'.csv'),data)
    summarize(systems,gates,group,modes,pairs,folder)
if __name__=='__main__':
    for group in ('pilot','main'):
        report(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results',MODES,lambda i:read(path(i)),
               [('frozen','frozen_reversed'),('learned','reversed')])
