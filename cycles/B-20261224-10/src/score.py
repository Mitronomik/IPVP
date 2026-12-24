"""Group by independent seed. Enumerate the outcome and the extra reading exactly."""
from world import *
import csv
from scipy.stats import norm,t
def csvfile(path,rows):
    with open(path,'w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader();out.writerows(rows)
def interval(vals):
    v=np.asarray(vals,float);h=t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=v.mean(),low=v.mean()-h,high=v.mean()+h,minimum=v.min(),maximum=v.max())
def summarize(rows,keys):
    out=[]
    for group in dict.fromkeys(tuple(x[k] for k in keys) for x in rows):
        sub=[x for x in rows if tuple(x[k] for k in keys)==group]
        assert len(sub) in (5,16)
        for k in sub[0]:
            if k not in keys+['seed']:
                out.append(dict(**dict(zip(keys,group)),metric=k,**interval([x[k] for x in sub])))
    return out
def wilson(passed,n):
    p=passed/n;z=norm.ppf(.975)
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return dict(count=int(passed),n=n,low=max(0.,mid-rad),high=min(1.,mid+rad))
def rate(q,rel):
    # q is the probability assigned to the original forecast, for conflict and agreement.
    acc=bs=0.
    for keep in [0,1]:
        for agrees in [0,1]:
            mass=(rel if keep else 1-rel)*(.8 if agrees==keep else .2)
            v=q[...,agrees]
            acc+=mass*np.where(v==.5,.5,(v>.5)==keep).mean()
            bs+=mass*((v-keep)**2).mean()
    return np.array([acc,bs])
def combine(r):
    # Empirical predictor correctness and independent 0.80 alternative.
    return np.array([r*.2/(r*.2+(1-r)*.8),r*.8/(r*.8+(1-r)*.2)])
def one(i,detail,profiles,examples,logs):
    g=seed(i)
    with zipfile.ZipFile(f'artifacts/learn_{g}.zip') as z:
        ps=questions(get(z,'base/forecast'),get(z,'image/forecast'))
        l=get(z,'loss')
        logs.append(dict(seed=g,seconds=json.loads(z.read('metadata.json'))['seconds'],loss_first=l[:100].mean(),
                         loss_last=l[-100:].mean(),image_final=get(z,'image/loss')[-1]))
    with zipfile.ZipFile(f'artifacts/test_{g}.zip') as z:
        stats={};totals={}
        for task,p in ps.items():
            raw=np.maximum(p,1-p).astype(float)
            for name in PASTS:
                pred=get(z,name+'/'+task+'/p').astype(float)
                val=np.where((p>.5)[None,:,None],pred,1-pred)
                for k,level in enumerate(['moderate','high']):
                    cols=np.arange(len(p))//(len(p)//2)==k
                    sub=val[:,cols,:]
                    stats[task,name,k]=r=dict(initial=raw[cols].mean(),trust=sub[:,:,0].mean(),
                               change=(sub[:,:,1]<.5).mean(),agree=(sub[:,:,2]>.5).mean(),
                               conflict_trust=sub[:,:,1].mean())
                    detail.append(dict(seed=g,task=task,history=name,level=level,**r))
                    if i in (0,5) and name in ('H','M','same_outcomes','blank'):
                        j=np.flatnonzero(cols)[0]
                        examples.append(dict(seed=g,group=0,task=task,history=name,level=level,question=j,raw_p1=p[j],
                            before_p1=pred[0,j,0],conflict_p1=pred[0,j,1],agree_p1=pred[0,j,2]))
            for regime in ('persist','reverse','neutral'):
                by={}
                for name in ('H','M'):
                    for k in (0,1):
                        bad=(name=='H')==bool(k)
                        rel=.74 if regime=='neutral' else (.50 if bad==(regime=='persist') else .98)
                        cols=np.arange(len(p))//(len(p)//2)==k
                        prob={}
                        for method,path in [('learned',name),('empty','blank'),('no_feedback','no_y_'+name),
                                           ('last4','last_'+name),('no_level','no_level_'+name)]:
                            v=get(z,path+'/'+task+'/p')[:,cols,1:].astype(float)
                            prob[method]=np.where((p[cols]>.5)[None,:,None],v,1-v)
                        prob['raw']=np.repeat(raw[cols,None],2,axis=1)
                        prob['sensor']=np.array([.2,.8])
                        prob['pooled']=combine(.75)
                        # Compute the two empirical rates from logs, with no supplied regime.
                        code=get(z,'past/code')
                        actual=get(z,'past/'+name)
                        observed=(actual[code//2==k]==code[code//2==k]%2).mean()
                        assert observed==(.50 if bad else 1.)
                        prob['count']=combine(observed)
                        prob['known']=combine(rel)
                        for method,q in prob.items():by.setdefault(method,[]).append(rate(q,rel))
                for method,vals in by.items():
                    acc,bs=np.mean(vals,axis=0)
                    totals[task,regime,method]=(acc,bs)
                    profiles.append(dict(seed=g,task=task,regime=regime,method=method,accuracy=acc,brier=bs))
        def val(h,k):return stats['old',h,k]['trust']
        high=val('M',1)-val('H',1)
        low=val('H',0)-val('M',0)
        fixed_h=val('same_outcomes',1)-val('H',1)
        fixed_l=val('H',0)-val('same_outcomes',0)
        initial=stats['old','H',1]['initial']
        A=initial>=.95 and min(high,low)>=.20 and min(fixed_h,fixed_l)>=.15
        def conflict(tasks,bad):
            return [stats[a,b,k]['change'] for a in tasks for b in ('H','M')
                    for k in (0,1) if ((b=='H')==bool(k))==bad]
        flip=min(conflict(['old','opposite'],True))
        false=max(conflict(['old','opposite'],False))
        agree=np.mean([stats['old',b,k]['agree'] for b in ('H','M') for k in (0,1)])
        Bpass=flip>=.75 and false<=.25 and agree>=.95
        flip_img=min(conflict(['images'],True));false_img=max(conflict(['images'],False))
        def pair(m):return totals['images','persist',m]
        ac,bs=pair('learned')
        vs_sensor=ac-pair('sensor')[0];vs_raw=ac-pair('raw')[0];bs_gain=pair('empty')[1]-bs
        C=flip_img>=.7 and false_img<=.30 and vs_sensor>=.05 and vs_raw>=.08 and bs_gain>=.01
        return dict(seed=g,initial=initial,high_gap=high,moderate_gap=low,same_outcome_high=fixed_h,
                    same_outcome_moderate=fixed_l,min_switch=flip,max_false_switch=false,agree=agree,
                    min_image_switch=flip_img,max_false_image_switch=false_img,image_accuracy=ac,
                    gain_sensor=vs_sensor,gain_raw=vs_raw,brier_gain=bs_gain,
                    image_count_delta=ac-pair('count')[0],reverse=totals['images','reverse','learned'][0],
                    neutral=totals['images','neutral','learned'][0],
                    A=int(A),B=int(Bpass),C=int(C),joint=int(A and Bpass and C))
def compute(group,dest=Path('results')):
    assert group in ('main','pilot')
    ids=range(5) if group=='pilot' else range(5,21)
    detail=[];profiles=[];examples=[];logs=[]
    rows=[one(i,detail,profiles,examples,logs) for i in ids]
    for name,data,keys in [('criteria',rows,[]),('behavior',detail,['task','history','level']),
                           ('transfer',profiles,['task','regime','method'])]:
        csvfile(dest/f'{group}-{name}.csv',data)
        csvfile(dest/f'{group}-{name}-summary.csv',summarize(data,keys))
    csvfile(dest/f'{group}-example.csv',examples)
    csvfile(dest/f'{group}-runs.csv',logs)
    summary={k:wilson(sum(x[k] for x in rows),len(rows)) for k in ['A','B','C','joint']}
    summary['pass']=summary['joint']['count']>=12 if group=='main' else None
    (dest/f'{group}-decision.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':compute(sys.argv[1])
