"""One row per trial design, model, and scenario, with seed-level paired contrasts."""
import json,csv,zipfile
from pathlib import Path
import numpy as np
from scipy.stats import t,binomtest

def write(name,data):
    fields=list(dict.fromkeys(k for row in data for k in row))
    with open(Path('results')/(name+'.csv'),'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader();writer.writerows(data)

def contrast(y,level=.95):
    v=np.asarray(y,dtype=float);n=len(v)
    assert n==10
    v[np.abs(v)<1e-12]=0
    std=v.std(ddof=1);err=std*t.ppf(.5+level/2,n-1)/(n**.5)
    positive=int((v>0).sum());ties=int((v==0).sum())
    return dict(n=n,mean=v.mean(),SD=std,level=level,lo=v.mean()-err,hi=v.mean()+err,
                positives=positive,ties=ties,p_sign=binomtest(positive,n-ties).pvalue if n>ties else None)

def analyze():
    runs=[];allrows=[];comp=[];means=[];contrasts=[]
    for f in sorted([*Path('artifacts').glob('*.zip'),*Path('followup/artifacts').glob('*.zip')]):
        with zipfile.ZipFile(f) as z:meta=json.loads(z.read('metadata.json'))
        data=meta.pop('metrics')
        runs.append(dict(artifact=str(f),**{k:v for k,v in meta.items() if k!='models'}))
        for role,metrics in data.items():
            for case,row in metrics.items():
                seed=meta['initial'] if meta['task']=='D2' else meta['models'][role]
                allrows.append(dict(task=meta['task'],index=meta['index'],role=role,initial=seed,case=case,**row))
    assert len(runs)==30 and len(allrows)==1500
    def select(task,role,case):
        rows=[r for r in allrows if (r['task'],r['role'],r['case'])==(task,role,case)]
        assert [r['index'] for r in rows]==list(range(10))
        return rows
    def series(task,role,case,metric='utility'):
        return np.array([r[metric] for r in select(task,role,case)])
    for task,role,case in dict.fromkeys((r['task'],r['role'],r['case']) for r in allrows):
        vals=select(task,role,case)
        means.append(dict(task=task,role=role,case=case,**{k:np.mean([r[k] for r in vals]) for k in vals[0] if k not in ('task','index','role','initial','case')}))
    def add(name,difference,level=.95,criterion=False):
        res=contrast(difference,level)
        if criterion:res['passes']=bool(res['positives']>=9 and res['mean']>.02)
        contrasts.append(dict(name=name,**res))
        for i,v in enumerate(difference):comp.append(dict(name=name,index=i,difference=v))
    add('K_primary',series('K','active','forced','success')-series('K','lamps','forced','success'),.975,True)
    add('D_primary',series('D','active','chosen')-.54,.975,True)
    for task in ('K','D'):
        for role in ('replay','external','lamps'):
            for case in ('chosen','forced'):
                add(task+'_active_minus_'+role+'_'+case,series(task,'active',case)-series(task,role,case))
    add('K_active_forced_minus_shuffle',series('K','active','forced')-series('K','active','shuffle'))
    add('K_active_chosen_minus_skip',series('K','active','chosen')-series('K','active','skip'))
    def cell(key):
        return series('D','external','chosen') if key=='RR' else series('D2',key,'chosen')
    for a,b in [('RT','RR'),('AT','AR'),('AT','RT'),('AR','RR')]:
        add(f'D2_{a}_minus_{b}',cell(a)-cell(b),criterion=a[1]!=b[1])
    add('D2_interaction',(cell('AT')-cell('AR'))-(cell('RT')-cell('RR')))
    for name,data in [('runs',runs),('scenarios',allrows),('averages',means),('differences',comp),('contrasts',contrasts)]:
        write(name,data)
    print('archives',len(runs),'rows',len(allrows),'aggregate scenarios',len(means))
    for c in contrasts:
        print(c['name'],'mean %.7f [%.7f, %.7f]'%(c['mean'],c['lo'],c['hi']),c['positives'])
    for r in means:
        if (r['task']=='D2' and r['case']=='chosen') or (r['task']=='K' and r['role']=='active' and r['case'] in ['chosen','mid','forced','skip','high']):
            print(r['task'],r['role'],r['case'],{k:round(float(v),6) for k,v in list(r.items())[3:]})
if __name__=='__main__':analyze()
