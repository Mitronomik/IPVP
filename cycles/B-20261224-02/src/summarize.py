"""One statistical unit per independently trained seed, never per synthetic history."""
import json,zipfile,csv
from pathlib import Path
import numpy as np
from scipy.stats import t,binomtest
def write(name,rows):
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def interval(v,level):
    v=np.array(v)
    sd=v.std(ddof=1);radius=sd*t.ppf(.5+level/2,len(v)-1)/np.sqrt(len(v))
    return dict(n=len(v),mean=v.mean(),sd=sd,level=level,lo=v.mean()-radius,hi=v.mean()+radius,
                positive=int((v>0).sum()),zero=int((v==0).sum()))
def summarize():
    folder=Path('artifacts')
    r=[];x=[];runs=[]
    for f in sorted(folder.glob('*.zip')):
        with zipfile.ZipFile(f) as z:meta=json.loads(z.read('metadata.json'))
        a=meta.pop('metrics');task=meta['task']
        runs.append(dict(artifact=str(f),**meta))
        if task=='X':
            for role in a:
                for case,row in a[role].items():
                    x.append(dict(kind=meta['kind'],index=meta['index'],role=role,seed=meta['seed']+37*(role=='observer'),case=case,**row))
        else:r.append(dict(task=task,index=meta['index'],seed=meta['seed'],comparison=a['accuracy']-a['gain'],**a))
    assert len(r)==32 and len(x)==240 and len(runs)==42
    write('runs',runs);write('repeats',r);write('transfer',x)
    summary={}
    for task in ['b0','b5']:
        data=[i for i in r if i['task']==task]
        assert [i['index'] for i in data]==list(range(16))
        v=np.array([i['gain'] for i in data])
        s=interval(v,.975)
        s['p_sign']=binomtest(s['positive'],len(v)-s['zero']).pvalue
        s['practical']=bool(s['lo']>.01)
        s['mean_success']=np.mean([i['accuracy'] for i in data])
        s['mean_control']=np.mean([i['comparison'] for i in data])
        summary[task]=s
    control=.5+.4*.35*2/3-.03
    for kind in ['seq','split']:
        def select(role,case):
            a=[i for i in x if i['kind']==kind and i['role']==role and i['case']==case]
            assert [i['index'] for i in a]==list(range(5))
            return a
        def values(role):return np.array([j['utility'] for j in select(role,'primary')])
        active=values('active');observer=values('observer')
        gain=active-control
        d=dict(control=control,gain=interval(gain,.95),active_observer=interval(active-observer,.95),
               criterion=bool(gain.min()>0 and gain.mean()>.01))
        for role in ['active','observer']:
            d[role]={}
            for case in dict.fromkeys(i['case'] for i in x):
                a=select(role,case)
                d[role][case]={k:np.mean([i[k] for i in a]) for k in a[0] if k not in ('kind','index','role','seed','case')}
        summary[kind]=d
    Path('results/summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for k in ['b0','b5']:print(k,summary[k])
    for k in ['seq','split']:
        s=summary[k]
        print(k,s['gain'],s['active_observer'])
        print('active and observer utility; active info, skip, accuracy')
        for a,b in s['active'].items():
            print(a,' '.join('%.6f'%v for v in [b['utility'],s['observer'][a]['utility'],b['info'],b['skip'],b['accuracy']]))
        print('repeat/change on D1',s['active']['single']['good_repeat'],s['active']['single']['good_change'])
if __name__=='__main__':summarize()
