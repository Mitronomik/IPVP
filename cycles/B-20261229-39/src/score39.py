"""Held-out scoring and frozen B38 coverage audit."""
import sys,csv
from pathlib import Path
import numpy as np
from scipy.stats import t
from run39 import ROOT,COHORT,SCENES,POLICIES,N,read
from coverage import coverage

OUT=Path(sys.argv[1]) if __name__=='__main__' and len(sys.argv)>1 else ROOT/'results'
OUT.mkdir(exist_ok=True,parents=True)

def write(name,rows):
    with (OUT/(name+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:round(float(v),10) if isinstance(v,(float,np.floating)) else v
                             for k,v in row.items()})

def interval(a):
    mean=np.mean(a)
    err=t.ppf(.975,len(a)-1)*np.std(a,ddof=1)/np.sqrt(len(a))
    return mean,mean-err,mean+err

def wilson(k,n):
    z=1.959963984540054
    c=(k+z*z/2)/(n+z*z)
    d=z*np.sqrt(k*(1-k/n)+z*z/4)/(n+z*z)
    return k/n,max(0.,c-d),min(1.,c+d)

def get(y,actions):
    return np.take_along_axis(y,actions[...,None],axis=-1)[...,0]

def score(a,key):
    records=[]
    decisions=[]
    for j,scene in enumerate(SCENES):
        pos=a['act'][:,j]
        event=a['event'][j]
        y=a['reading'][j]
        baseline=get(y,pos[1])[:,20:].sum(1)
        for k,policy in enumerate(POLICIES):
            hit=get(event,pos[k])
            seen=get(y,pos[k])
            free=hit[:,4:20]
            final=hit[:,20:]
            gain=seen[:,20:].sum(1)-baseline
            changed=pos[k,:,20]!=a['old']
            movement=np.diff(pos[k,:,:20],axis=1)[:,3:]!=0
            records.append(dict(**key,scene=scene,policy=policy,contact=free.any(1).mean(),
              first6=free[:,:6].any(1).mean(),free=free.mean(),final=final.mean(),
              shift=changed.mean(),changes=movement.sum(1).mean(),gain=gain.mean(),
              signal=seen[:,4:20].mean(),confirm=seen[:,20:].mean()))
            if k==0:
                q=a['pred'][j]
                delta=q.max(1)-q[np.arange(N),a['old']]
                forecast=changed&(delta>=.35)
                certified=forecast&free.any(1)&(final.sum(1)>=4)&(gain>=3)
                decisions.append(dict(**key,scene=scene,forecast=forecast.mean(),
                   certified=certified.mean(),count=int(certified.sum()),pred_gain=delta.mean(),
                   true_gain=(final.mean()-hit[:,:4].mean())*.83,
                   median_contact_capped=np.median(np.where(free.any(1),free.argmax(1)+1,17))))
    return records,decisions

def main():
    periods,lines,systems,records,decisions=[],[],[],[],[]
    for row in COHORT:
        seed=int(row['seed'])
        g=int(row['g'])
        key=dict(group='pilot' if row['group']=='pilot' else row['origin'],seed=seed,g=g)
        old=list(coverage(row))
        periods.extend(old)
        for p in range(4,17):
            sub=[r for r in old if r['period']==p]
            rates=np.array([r['missed'] for r in sub])
            lines.append(dict(**key,period=p,checks=sub[0]['checks'],lowest=rates.min(),
                     highest=rates.max(),**{k:np.mean([r[k] for r in sub]) for k in ('missed','uniform','excess')}))
        meta,a=read(ROOT/f'artifacts/clock_{seed}.zip')
        assert meta['row']==row and meta['scenes']==SCENES and meta['policies']==POLICIES
        rec,dec=score(a,key)
        records.extend(rec)
        decisions.extend(dec)
        hidden={s['policy']:s for s in rec if s['scene']=='hidden'}
        net=hidden['net']
        iid=next(r for r in rec if r['scene']=='iid' and r['policy']=='net')
        aligned=next(r for r in rec if r['scene']=='aligned' and r['policy']=='net')
        vs={p:net['final']-hidden[p]['final'] for p in ['masked','random']}
        checks=dict(diagnosis=dec[0]['certified']>=.60,contact=net['contact']>=.80,
              gain=min(vs.values())>=.40,absent=dec[1]['forecast']<=.15,
              drift=dec[3]['forecast']<=.15,retain=aligned['final']>=.80,
              chance=abs(iid['free']-1/g)<=.02)
        systems.append(dict(**key,diagnosis=dec[0]['certified'],contact=net['contact'],
            future=net['final'],minus_masked=vs['masked'],minus_random=vs['random'],
            false_absent=dec[1]['forecast'],false_iid=dec[3]['forecast'],
            retain=aligned['final'],iid_error=iid['free']-1/g,
            failed=' '.join(k for k,v in checks.items() if not v),passed=int(all(checks.values()))))
    for k,data in [('coverage_phases',periods),('coverage_lines',lines),('systems',systems),
                   ('strategies',records),('diagnosis',decisions)]:
        write(k,data)
    summary,tests=[],[]
    for group in ('16','16F','pilot'):
        def select(rows):
            return [r for r in rows if r['group']==group]
        selected=select(systems)
        n=len(selected)
        def add(label,measure):
            mean,lo,hi=measure
            tests.append(dict(group=group,metric=label,n=n,mean=mean,lower=lo,upper=hi))
        add('pass',wilson(sum(s['passed'] for s in selected),n))
        for field in list(systems[0])[3:-2]:
            add(field,interval([s[field] for s in selected]))
        for metric in ('checks','lowest','highest','missed','uniform','excess'):
            add('B38_'+metric,interval([s[metric] for s in select(lines) if s['period']==s['g']]))
        for scene in SCENES:
            data=[r for r in select(records) if r['scene']==scene]
            for policy in POLICIES:
                sub=[r for r in data if r['policy']==policy]
                assert len(sub)==n
                summary.append(dict(group=group,scene=scene,policy=policy,n=n,
                       **{k:np.mean([r[k] for r in sub]) for k in list(records[0])[5:]}))
                if policy=='net':
                    ref=sub
                else:
                    for part in ('free','final'):
                        add(scene+'_'+part+'_minus_'+policy,interval([a[part]-b[part] for a,b in zip(ref,sub)]))
    write('summary',summary)
    write('intervals',tests)

if __name__=='__main__':
    main()
