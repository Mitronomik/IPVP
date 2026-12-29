"""Fresh environment, changed timing, no update or model selection."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from market import ROOT,COHORT,read,save,same,fresh,pool,evaluation,M
from agent import rollout
import score37

TIMES=[6,9,12,15,18]
def run(job):
    row,action=job
    seed=int(row['seed'])
    _,a=read(ROOT/f'artifacts/budget_{seed}.zip')
    net={k:a[k] for k in ('w','b','v','c')}
    dest=ROOT/f'artifacts/timing_{seed}.zip'
    testseed=seed+100000
    meta=dict(seed=seed,testseed=testseed,times=TIMES,strategies=['network','fixed','stay'])
    if action!='score':
        cases=fresh(dict(row,seed=str(testseed)))
        p=pool(cases)
        t=evaluation(p,np.random.default_rng([testseed,373]),stress=False)
        # Couple all schedules using the two stationary offer streams.
        static=t['jobs'][:4*M].reshape(2,2*M,24,2)
        jobs=[*static]
        for j in TIMES:
            for i in [0,1]:
                jobs.append(np.concatenate([static[i,:,:j],static[1-i,:,j:]],axis=1))
        t['jobs']=np.vstack(jobs)
        t['life']=np.tile(t['life'][:2*M],len(jobs))
        t['pair']=np.tile(np.arange(2*M),len(jobs))
        del t['regime']
        runs=[rollout(p,t,'network',net),rollout(p,t,'fixed',schedule=a['fixed'][t['life']//2-1]),
              rollout(p,t,'stay')]
        data=dict(**{'cases_'+k:v for k,v in cases.items()},**t,
                 act=np.stack([r['act'] for r in runs]),expected=np.stack([r['expected'].sum(1) for r in runs]),
                 realized=np.stack([r['actual'].sum(1) for r in runs]))
        if action=='fit':
            save(dest,meta,data)
    m,b=read(dest)
    assert m==meta
    if action=='replay':
        same(b,data)
    group='pilot' if row['group']=='pilot' else row['origin']
    acts=b['act'][0].reshape(-1,2*M,24)
    value=b['expected'].reshape(3,-1,2*M).mean(2)/24
    rows=[]
    for j,time in enumerate(TIMES):
        for i,k in enumerate(['NR','RN']):
            idx=2+j*2+i
            after=acts[idx]
            before=acts[i]
            assert np.array_equal(after[:,:time+1],before[:,:time+1])
            target=1-i
            rate=(after[:,time:]==target).mean()
            rows.append(dict(group=group,seed=seed,world=k,change=time,
               new=rate,increase=rate-(before[:,time:]==target).mean(),
               late=(after[:,-6:]==target).mean()-(after[:,-6:]==i).mean(),
               expected=value[0,idx],minus_fixed=value[0,idx]-value[1,idx],
               minus_stay=value[0,idx]-value[2,idx]))
    return rows

if __name__=='__main__':
    assert sys.argv[1] in ('fit','replay','score')
    if len(sys.argv)>2:
        score37.OUT=Path(sys.argv[2])
    with ProcessPoolExecutor(max_workers=8) as executor:
        rows=sum(executor.map(run,[(row,sys.argv[1]) for row in COHORT]),[])
    score37.write('timing_systems',rows)
    summary=[]
    for g in ['16','16F','pilot']:
        lines=sorted({r['seed'] for r in rows if r['group']==g})
        for time in [*TIMES,'novel']:
            for world in ['NR','RN','both']:
                sub=[r for r in rows if r['group']==g and (r['world']==world or world=='both')
                     and (r['change']==time or (time=='novel' and r['change']!=12))]
                for field in list(rows[0])[4:]:
                    vals=[np.mean([r[field] for r in sub if r['seed']==s]) for s in lines]
                    avg,lo,hi=score37.interval(vals)
                    summary.append(dict(group=g,change=time,world=world,metric=field,n=len(lines),
                                mean=avg,lower=lo,upper=hi,positive=sum(v>0 for v in vals)))
    score37.write('timing_summary',summary)
    print(sys.argv[1],'24 systems, 4608 fresh cases, 30720 paired switch episodes, identical prefixes')
