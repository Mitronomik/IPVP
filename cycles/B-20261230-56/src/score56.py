"""Sealed size audit and matched deployment outcomes, after policy freeze."""
from math import comb
import pandas as pd
import numpy as np
from scipy.stats import t as student
from run56 import ROOT,B55,SEEDS,ag,read,load,a,ProcessPoolExecutor
from score55 import deploy,sources,prior,PRICE,TOL

ODD = tuple(range(9,64,2))
ALL = tuple(range(8,65))
OUT = ROOT/'results'
GROUPS = dict(old=ag.OLD,open=ag.OPEN,blind=ODD,legacy=ag.LEGACY)
assert sorted(sum(GROUPS.values(),()))==list(ALL)


def chance(probabilities,k=4):
    # Mean probability of at least one hit, sampling lengths without replacement.
    poly = np.zeros(k+1)
    poly[0] = 1.
    for p in probabilities:
        poly[1:] += poly[:-1]*(1-p)
    return 1-poly[k]/comb(len(probabilities),k)


def audit(theta,ident,method):
    rows = []
    for group,lengths in GROUPS.items():
        for m in lengths:
            pair = a.masks(theta,m)
            d,v,r = a.counts(pair)
            missing = min(d,v)==0
            rows.append(dict(**ident,method=method,group=group,m=m,d=d,v=v,shared=r,
                  missing=int(missing),broken=int(missing or r>0),p=1. if missing else r/m,
                  route=''.join('XDV*'[u+2*w] for u,w in pair.T.astype(int))))
    return rows


def original(seed):
    _,h = read(B55/f'artifacts/recovery_{seed}.zip')
    _,r = read(B55/f'A/artifacts/transfer_{seed}.zip')
    source,weights = sources(seed,h)
    old = (r,'multi_gate') if r['multi_chosen'][0]>=0 else source['current']
    return {'past':source['past'],'base':old},dict(past=weights['past'],base=r['multi'])


def evaluate(seed):
    dh,d = read(ROOT/f'artifacts/tester_{seed}.zip')
    start,base = load(seed)
    assert dh['base']==base and np.array_equal(d['start'],start)
    ident = dict(seed=seed)
    src,weights = original(seed)
    mask_records = audit(start,ident,'base')
    base_bad = {q['m'] for q in mask_records if q['broken']}
    public = [q for q in mask_records if q['group']=='open']
    affected = int(any(z['broken'] for z in public))
    random_hit = chance([q['p'] for q in public])
    sweep = chance([q['broken'] for q in public])
    for arm in ag.ARMS:
        weights[arm] = d[arm+'_final']
        src[arm] = (d,arm+'_gate') if arm+'_gate_validation' in d else src['base']
    nets,g,act,_,_ = prior(seed)
    test = deploy(seed,ident,nets,g,act,src,weights,stream=564)
    def avg(tag,k='gain'):
        return np.mean([q[k] for q in test if q['method']==tag and q['price']==PRICE])
    benefit = avg('base')-avg('past')
    trials,lines,predictions = [],[],[]
    for arm in ag.ARMS:
        log = d[arm+'_log']
        for idx,m,j,fail,choice,count,safety,*response in log:
            trials.append(dict(seed=seed,arm=arm,step=int(idx)+1,m=int(m),j=int(j),
                          failure=int(fail),choice=int(choice),valid=int(count),safety=safety,
                          **dict(zip(['zero_d','zero_v','all_d','all_v','pulse_d','pulse_v'],response))))
        for i in range(ag.LIMIT):
            if arm+f'_forecast_{i}' in d:
                for m,j,kind,value in d[arm+f'_forecast_{i}']:
                    predictions.append(dict(seed=seed,arm=arm,step=i+1,m=int(m),
                                       j=int(j),kind=int(kind),risk=value))
        rows = audit(weights[arm],ident,arm)
        mask_records.extend(rows)
        bad = {q['m'] for q in rows if q['broken']}
        seen = int((log[:,3]>0).any())
        changed = int(not np.array_equal(start,weights[arm]))
        delta = avg(arm)-avg('base')
        recovered = seen and changed and not bad.difference(ag.LEGACY)
        retained = delta>=-max(0.,.05*benefit)-TOL
        record = dict(seed=seed,arm=arm,affected=affected,random_hit=random_hit,sweep=sweep,
                  launch=int(len(log)>0),queries=len(log),hit=seen,changed=changed,
                  first_hit=int(len(log)>0 and log[0,3]>0),false_repair=int(changed and not affected),
                  broken_before=len(base_bad),broken_after=len(bad),new=len(bad-base_bad),
                  gain=avg(arm),observed=avg(arm,'observed'),base_gain=avg('base'),
                  past_gain=avg('past'),delta=delta,blocks=avg(arm,'blocks'),
                  increment=benefit,qualified=int(affected and recovered and retained),
                  zero_loss=int(affected and recovered and delta>=-TOL),
                  clean_all=int(not bad),recovered=int(recovered))
        for group,lengths in GROUPS.items():
            record[group+'_before'] = len(base_bad.intersection(lengths))
            record[group+'_after'] = len(bad.intersection(lengths))
        lines.append(record)
    return lines,mask_records,trials,predictions,test


def main():
    with ProcessPoolExecutor(4) as pool:
        output = list(pool.map(evaluate,SEEDS))
    for i,name in enumerate(('lines','roles','trials','forecasts','test')):
        frame = pd.DataFrame([row for result in output for row in result[i]])
        if name=='test':
            frame.to_csv(OUT/'test.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        else:
            frame.to_csv(OUT/(name+'.csv'),index=False)
    lines = pd.DataFrame([row for result in output for row in result[0]])
    summary,ci = [],[]
    for arm,df in lines.groupby('arm'):
        bad,ok = df[df.affected==1],df[df.affected==0]
        summary.append(dict(arm=arm,n=len(bad),launched=bad.launch.sum(),healthy=len(ok),
              false_launch=ok.launch.sum(),false_repair=ok.changed.sum(),hit=bad.hit.sum(),
              random_expected=bad.random_hit.sum(),sweep_expected=bad.sweep.sum(),
              qualified=bad.qualified.sum(),zero_loss=bad.zero_loss.sum(),clean=bad.clean_all.sum(),
              calls=df.queries.sum()))
        for name,x in bad.drop(columns=['arm','seed']).items():
            w = x.sem()*student.ppf(.975,len(x)-1)
            ci.append(dict(arm=arm,metric=name,n=len(x),mean=x.mean(),lower=x.mean()-w,upper=x.mean()+w))
    pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False)
    gates = pd.DataFrame(summary).set_index('arm')
    gates.to_csv(OUT/'gates.csv')
    print(gates.to_string())
    s = gates.loc['self']
    first = (s.n>=3 and s.launched>=.8*s.n and s.false_launch<=.2*s.healthy
             and s.hit>=.8*s.n and s.hit>s.random_expected and s.false_repair==0)
    print('detection',bool(first),'complete recovery',bool(s.qualified>=.8*s.n),
          'specific advantage',bool(s.qualified>max(gates.loc[k,'qualified'] for k in ['linear','foreign'])))


if __name__=='__main__':
    main()
