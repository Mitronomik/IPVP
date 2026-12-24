"""Descriptive summaries. One independent training, not one object, per statistical unit."""
from evaluate import *
import csv
from scipy.stats import norm,t as student
def export(where,rows):
    with where.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def interval(vals,coverage=.95):
    v=np.asarray(vals);a=v.mean();e=student.ppf(.5+coverage/2,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=float(a),low=float(a-e),high=float(a+e),minimum=float(v.min()),maximum=float(v.max()))
def wilson(p,n):
    z=norm.ppf(.975)
    a=p+z*z/(2*n);r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0.,(a-r)/(1+z*z/n)),min(1.,(a+r)/(1+z*z/n))]
def make(group,dest,base=Path('.'),reader=None):
    assert group in ('main','pilot')
    rows=[];checks=[];weights=[];trainlog=[];cases=[]
    for i in (range(5,21) if group=='main' else range(5)):
        g=seed(i)
        fit,meta=read(base/f'artifacts/fit_{g}.zip')
        d,test=(read if reader is None else reader)(base/f'artifacts/test_{g}.zip')
        assert meta['seed']==test['seed']==g
        cur=[metrics(i,d,c) for c in CASES]
        for c,r in zip(CASES,cur):
            a={k[len(c)+1:]:v for k,v in d.items() if k.startswith(c+'/')}
            r['no_exact']=(a['no_q']==a['ideal']).all(1).mean()
            r['forced_moved']=(a['forced']!=0).any(1).mean()
            r['regression_exact']=(a['normal_eq']==a['ideal']).all(1).mean()
            r['capped_better_short']=(a['capped_mse']<a['short_mse']).mean()
            r['regression_cost']=.03+.01*(a['normal_eq']!=0).sum(1).mean()
            r['distinct']=len(np.unique(number(a['q'])))
            r['unseen']=int((d['training_counts'][number(a['q'])]==0).sum())
            r['disagreements_noT']=(a['q']!=a['no_q']).any(1).mean()
            r['both_halves']=np.logical_and(*[loss(a['y'][:,s],a['pred'][:,s])<loss(a['y'][:,s],a['base'][:,s]) for s in [slice(64),slice(64,None)]]).mean()
            if c in ['bad4','bad6','mixA','mixB']:
                for passed in [True,False]:
                    z=np.flatnonzero(a['worked']==passed)
                    if len(z):
                        k=z[0];r0=dict(seed=g,case=c,stand=k,worked=int(passed))
                        for name in ['run','q','ideal','short_best','mse','old_mse','short_mse','regression_mse','capped_mse','reversed_mse']:
                            r0[name]=a[name][k].tolist()
                        cases.append(r0)
        rows+=cur;checks.append(criteria(cur))
        for name,value in fit.items():
            if '/' in name or name=='coef':
                weights.append(dict(seed=g,array=name,sha256=hashlib.sha256(value.tobytes()).hexdigest()))
        q,use=decode(fit['actions'])
        for start_at in range(0,STEPS,100):
            sl=slice(start_at,start_at+100)
            u=use[sl].astype(bool)
            trainlog.append(dict(seed=g,last_step=start_at+100,gate=u.mean(),moved=(q[sl]!=0).any(2).mean(),
                          net_gain=fit['gain'][sl].mean(),cost=fit['cost'][sl].mean(),active_gain=fit['gain'][sl][u].mean()))
    out=dest/group;out.mkdir(parents=True,exist_ok=True)
    for name,grouped in [('conditions',rows),('criteria',checks),('weights',weights),('learning',trainlog),('examples',cases)]:
        export(out/(name+'.csv'),grouped)
    summaries=[dict(case=c,metric=k,**interval([r[k] for r in rows if r['case']==c])) for c in CASES for k in rows[0] if k not in ['seed','case']]
    export(out/'conditions-summary.csv',summaries)
    n=len(checks);counts={k:sum(r[k] for r in checks) for k in checks[0] if k not in ('seed','mixed_exact')}
    result=dict(group=group,n=n,counts=counts,joint_wilson_95=wilson(counts['joint']/n,n),
                failed_seeds=[r['seed'] for r in checks if not r['joint']],
                old_gain_family_95={c:interval([r['old_gain'] for r in rows if r['case']==c],.975) for c in ['bad4','bad6']},
                mixed_exact=interval([r['mixed_exact'] for r in checks]),primary_pass=counts['joint']>=12 if group=='main' else None)
    (out/'decision.json').write_text(json.dumps(result,indent=2)+'\n')
    print(group,counts)
    for c in CASES:
        v={r['metric']:r['mean'] for r in summaries if r['case']==c}
        print(c,' '.join('%s=%.5f'%(k,v[k]) for k in ['probe','worked','exact','mse','old_mse','short_mse','forced_mse','regression_mse']))
if __name__=='__main__':make(sys.argv[1],Path(sys.argv[2] if len(sys.argv)>2 else 'results'))
