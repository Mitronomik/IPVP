"""Summaries at the level of independently fitted controller pairs."""
from exam import *
from scipy.stats import t as student,norm
import csv
def export(f,items):
    with f.open('w',newline='') as handle:
        wr=csv.DictWriter(handle,list(items[0]),lineterminator='\n')
        wr.writeheader();wr.writerows(items)
def ci(xs):
    a=np.asarray(xs,float);m=float(a.mean())
    h=float(student.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return dict(mean=m,low=m-h,high=m+h,minimum=float(a.min()),maximum=float(a.max()))
def wilson(f,n):
    p=f/n;z=norm.ppf(.975);v=1+z*z/n
    a=p+z*z/(2*n);b=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return [max(0,(a-b)/v),min(1,(a+b)/v)]
def make(group,dest):
    wh=dest/group;wh.mkdir(exist_ok=True,parents=True)
    checks=[];rows=[];ex=[];hashes=[];learning=[];keys=[]
    assert group in ['main','pilot']
    for i in (range(5) if group=='pilot' else range(5,21)):
        g=seed(i)
        m,w=read(ROOT/f'artifacts/fit_{g}.zip')
        q,d=read(ROOT/f'artifacts/exam_{g}.zip')
        assert m['seed']==q['seed']==g
        for k,r in w.items():
            if k.count('/')==3:hashes.append(dict(seed=g,member=k,sha256=hashlib.sha256(r.tobytes()).hexdigest()))
        for arm in ARMS:
            agent=restore(g,w,arm)[0]
            vals=agent.table()[0]
            table=vals[:9].reshape(3,3)
            rule=np.where(table.max(1)>vals[9],table.argmax(1),-1)
            for cue in range(3):
                keys.append(dict(seed=g,arm=arm,cue=cue,key=w['key'][cue],learned=rule[cue],
                            calibration=d['cal_table'][cue],stop=vals[-1],**{'choice'+str(j):v for j,v in enumerate(table[cue])}))
            trace=w[arm+'/trace'].reshape(STEPS//100,100,7).mean(1)
            for j,line in enumerate(trace):
                learning.append(dict(seed=g,arm=arm,through_step=100*(j+1),
                    **dict(zip(('opened','completed','steps','gain','ce','objective','brier'),line))))
        for mode,L in CONDITIONS:
            pair=[row(g,d,mode,k) for k in ARMS]
            rows.extend(pair)
            if mode=='repeat':
                checks.append(criteria(*pair))
                prefix=mode+'/linked/'
                for j in [0,1]:
                    example=dict(seed=g,stand=j,initial_x=d['repeat/x'][j])
                    for k in ('cue','cards','goal'):
                        example[k]=d['repeat/'+k][j].tolist()
                    for k in ('path','measure','active_p','passive_p','upstream_p','sealed_p','changed_p'):
                        example[k]=d[prefix+k][j].tolist()
                    ex.append(example)
    summary=[]
    for mode,L in CONDITIONS:
        for arm in ARMS:
            a=[r for r in rows if r['mode']==mode and r['arm']==arm]
            for k in list(rows[0])[3:]:
                summary.append(dict(mode=mode,arm=arm,metric=k,**ci([r[k] for r in a])))
    n=len(checks);counts={k:sum(r[k] for r in checks) for k in checks[0] if k not in ('seed','paired_gap')}
    decision=dict(group=group,n=n,counts=counts,pass_wilson_95=wilson(counts['passed'],n),
           gap=ci([r['paired_gap'] for r in checks]),failed=[r['seed'] for r in checks if not r['passed']],
           passed=counts['passed']>=12 if group=='main' else None)
    for k,data in [('criteria',checks),('conditions',rows),('summary',summary),('examples',ex),
                   ('learning',learning),('weights',hashes),('mapping',keys)]:export(wh/(k+'.csv'),data)
    (wh/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
    print(group,counts,decision['gap'])
    for r in summary:
        if r['mode']=='repeat' and r['metric'] in ['reach','active_joint','stop','sealed_unsure','random_reach','replay_reach','upstream_wrong_bias','upstream_unsure','active_brier','simple_joint']:
            print(r['arm'],r['metric'],round(r['mean'],7))
if __name__=='__main__':make(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/'results')
