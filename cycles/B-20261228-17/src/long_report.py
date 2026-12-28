"""Append-only follow-up on the same histories. Prompted trials are diagnostic."""
from revisit import *
sys.path.insert(0,str(ROOT/"src"))  # Restore local priority after the archive reader import.
from report import subset,write,wilson
def event(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0])+1 if len(ix) else -1
def segment(v):
    strike=event(np.convolve((v==2).astype(int),np.ones(16,int),mode='valid')>=14)
    return strike+15 if strike>0 else -1
def describe(group,out):
    d=out/group;d.mkdir(exist_ok=True,parents=True)
    records=[];systems=[];summary=[];plots=[]
    for i,info in enumerate(pool):
        if info['group']!=group:continue
        g=info['seed'];st=info['stratum']
        m,w=read(archive(i));q,data=read(path2(i))
        assert q['seed']==m['seed']==g
        baseline=evaluation(dict(**m,arrays=w))
        for r,case in enumerate(m['runs']):
            actions=data[f'{r}/action']
            e=case['end'];k=case['target']
            assert np.array_equal(actions[:192,:,:2],w[f'{r}/action'][e:,:,:2])
            for ci,ctrl in enumerate(CONTROLLERS):
                h=subset(baseline,controller=ctrl,story=r)[0]
                for label,start in [('free',0),('prompt',2)]:
                    a,b=actions[:,ci,start:start+2].T
                    for duration in [192,768]:
                        x=a[:duration];y=b[:duration]
                        probe=event(x==2);delta=event(x!=y)
                        if probe==-1:assert delta==-1
                        if delta!=-1:assert 0<probe<delta
                        comeback=segment(x);false=segment(y)
                        yes=(x[-96:]==2).mean();no=(y[-96:]==2).mean();stay=(y[-96:]==k).mean()
                        ret=int(yes>=.80 and no<=.10 and stay>=.75 and 0<probe<delta)
                        complete=int(ret and h['stop'] and h['replace'])
                        if duration==192 and label=='free':
                            assert (probe,delta,comeback,ret,complete)==(h['first_test'],h['first_difference'],h['return_day'],h['return_ok'],h['complete'])
                        records.append(dict(seed=g,stratum=st,controller=ctrl,story=r,mode=label,horizon=duration,
                            absent_192=int(h['first_test']==-1),baseline=h['complete'],first_probe=probe,diverge=delta,
                            time=comeback,spurious=int(false>0),restored=yes,permanent=no,stay=stay,
                            tests_permanent=int((y==2).sum()),ret=ret,complete=complete,
                            mean_cost=PRICES[x].mean(),mean_loss=data[f'{r}/loss'][:duration,ci,start].mean(),
                            final_loss=data[f'{r}/loss'][duration-96:duration,ci,start].mean()))
        for ci,ctrl in enumerate(CONTROLLERS):
            for z in range(0,768,16):
                seg=np.stack([data[f'{r}/action'][z:z+16,ci] for r in range(4)])
                plots.append(dict(seed=g,stratum=st,controller=ctrl,start=z+1,end=z+16,
                     **dict(zip(q['worlds'],(seg==2).mean(axis=(0,1))))))
        for ctrl in CONTROLLERS:
            for label in ('free','prompt'):
                for duration in (192,768):
                    keys=dict(seed=g,stratum=st,controller=ctrl,mode=label,horizon=duration)
                    sub=subset(records,**keys)
                    assert len(sub)==4
                    complete=sum(r['complete'] for r in sub)
                    systems.append(dict(**keys,stories=4,complete=complete,passed=int(complete>=3),
                         ret=sum(r['ret'] for r in sub),no_probe=sum(r['first_probe']<0 for r in sub),
                         mean_loss=np.mean([r['mean_loss'] for r in sub])))
    for st in ('16','16F'):
        for ctrl in CONTROLLERS:
            for label in ('free','prompt'):
                for duration in (192,768):
                    keys=dict(stratum=st,controller=ctrl,mode=label,horizon=duration)
                    sub=subset(records,**keys);sy=subset(systems,**keys)
                    n=len(sy);passed=sum(r['passed'] for r in sy)
                    absent=subset(sub,absent_192=1)
                    lo,hi=wilson(passed,n)
                    row=dict(**keys,n=n,passed=passed,lo=lo,hi=hi,stories=len(sub),absent=len(absent),
                        recovered_absent=sum(v['ret'] for v in absent),complete_absent=sum(v['complete'] for v in absent),
                        ret=sum(r['ret'] for r in sub),complete=sum(r['complete'] for r in sub),
                        spurious=sum(r['spurious'] for r in sub),lost=sum(r['baseline'] and not r['complete'] for r in sub),
                        gained=sum(not r['baseline'] and r['complete'] for r in sub))
                    for metric in ('first_probe','diverge','time'):
                        v=[r[metric] for r in sub if r[metric]>0]
                        row[metric+'_n']=len(v)
                        row[metric+'_median']=np.median(v) if v else ''
                    for metric in ('mean_cost','mean_loss','final_loss','restored','permanent','stay','tests_permanent'):
                        row[metric]=np.mean([r[metric] for r in sub])
                    summary.append(row)
                    if ctrl in ('memory','continued','periodic'):
                        print(group,st,ctrl,label,duration,'passed',passed,'joint',row['complete'],'return',row['ret'],
                              'tested',row['first_probe_n'],'false',row['spurious'])
    for k,rows in [('stories',records),('systems',systems),('summary',summary),('curves',plots)]:write(d/(k+'.csv'),rows)
if __name__=='__main__':
    for group in ('pilot','main'):describe(group,Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/long')
