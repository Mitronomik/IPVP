"""Recompute the aggregate statistics at the level of independent seeds."""
from assess import *
from scipy.stats import t,norm
import csv
def export(path,rows):
    with open(path,'w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def interval(vals,alpha=.05):
    u=np.array(vals,float)
    n=len(u)
    h=t.ppf(1-alpha/2,n-1)*u.std(ddof=1)/np.sqrt(n)
    return dict(n=n,mean=u.mean(),low=u.mean()-h,high=u.mean()+h,minimum=u.min(),maximum=u.max())
def summarize(rows,keys):
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        sub=[x for x in rows if tuple(x[k] for k in keys)==group]
        assert len(sub) in (5,16)
        for k in sub[0]:
            if k not in keys+['seed']:
                yield dict(**dict(zip(keys,group)),metric=k,**interval([x[k] for x in sub]))
def wilson(passed,n):
    z=norm.ppf(.975);p=passed/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(count=int(passed),n=n,low=max(0.,mid-rad),high=min(1.,mid+rad))
def extras(g,data,est,rows):
    for group in ('main','transfer'):
        v,x,c,maj,lone,q,split=unpack(data,group)
        ys=est[group+'/truth']
        wrong=(ys!=maj)
        for method in ('R','D','majority','bayes','repeatability'):
            pred=est[group+'/'+method]
            true=pred==ys
            two=split&wrong
            one=split&~wrong
            badpair=two&q
            badsingle=one&q
            unanimous=(~split)&wrong
            false_pair=one&(pred!=maj)
            rows.append(dict(seed=g,group=group,method=method,all_splits=int(two.sum()+one.sum()),
                all_double_errors=int(two.sum()),all_single_errors=int(one.sum()),
                all_double_recall=true[two].mean(),all_single_recall=true[one].mean(),
                critical_double_hits=int(true[badpair].sum()),critical_single_hits=int(true[badsingle].sum()),
                critical_double_total=int(badpair.sum()),critical_single_total=int(badsingle.sum()),
                critical_false_double=int((false_pair&q).sum()),critical_misses=int((badpair&~true).sum()),
                unanimous_wrong=int(unanimous.sum()),unanimous_wrong_detected=int(true[unanimous].sum())))
def compute(group,dest):
    assert group in ('pilot','main')
    ids=range(5) if group=='pilot' else range(5,21)
    output=dest/group;output.mkdir(parents=True,exist_ok=True)
    results=[];check=[];curve=[];limits=[];errors=[];weights=[];loss=[];allpred={}
    for i in ids:
        g=seed(i)
        raw,meta=read(ROOT/f'artifacts/test_{g}.zip')
        assert meta['g']==g
        est={}
        analyze(i,raw,results,check,curve,limits,est)
        extras(g,raw,est,errors)
        allpred.update({str(g)+'/'+k:u for k,u in est.items()})
        with zipfile.ZipFile(ROOT/f'artifacts/fit_{g}.zip') as z:
            for name in sorted(k for k in z.namelist() if '/' in k):
                weights.append(dict(seed=g,member=name,sha256=hashlib.sha256(z.read(name)).hexdigest()))
            val=np.load(io.BytesIO(z.read('loss.npy')),allow_pickle=False)
            for k,arm in enumerate(ARMS):
                for b in range(0,STEPS,100):
                    loss.append(dict(seed=g,arm=arm,through=b+100,cross_entropy=val[b:b+100,k].mean()))
    for fn,data,keys in [('metrics',results,['group','method']),('criteria',check,['arm']),
                         ('history',curve,['arm','past']),('twins',limits,['arm','subset']),
                         ('learning',loss,['arm','through']),('errors',errors,['group','method'])]:
        export(output/(fn+'.csv'),data)
        export(output/(fn+'-summary.csv'),list(summarize(data,keys)))
    export(output/'weights.csv',weights)
    path=ROOT/f'artifacts/baselines_{group}.zip'
    if path.exists():same(read(path)[0],allpred)
    else:dump(path,dict(group=group,order=['S','P']),allpred)
    report={}
    for arm in ARMS:
        sub=[r for r in check if r['arm']==arm]
        counts={k:wilson(sum(x[k] for x in sub),len(ids)) for k in ('coverage','exact','advantage','history','joint')}
        counts['failed_seeds']=[x['seed'] for x in sub if not x['joint']]
        counts['simultaneous_95']={k:interval([x[k] for x in sub],.025) for k in ('vs_majority','vs_reset')}
        report[arm]=counts
        print(group,arm,counts['joint']['count'],'of',len(ids),'passed; mean exact',np.mean([x['critical'] for x in sub]))
    report['pass_primary']=report['R']['joint']['count']>=12 if group=='main' else None
    (output/'decision.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':compute(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
