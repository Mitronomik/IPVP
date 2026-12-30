"""B56A stage 2: measure the fixed interventions by source line."""
from transfer56 import A,SEEDS_A,SIZES,METHODS,read,np,a
from run56 import test
from score56 import chance,student,pd

OUT = A/'results'


def evaluate(seed,policies,attempts,truth):
    _,d = read(A/f'artifacts/panel_{seed}.zip')
    for idx,theta in enumerate(d['theta']):
        tag = dict(seed=seed,index=d['indices'][idx])
        proba = {}
        empty,overlap = 0,0
        for m in SIZES:
            pair = a.masks(theta,m)
            n,v,both = a.counts(pair)
            proba[m] = 1. if min(n,v)==0 else both/m
            empty += min(n,v)==0
            overlap += both>0
            truth.append(dict(**tag,m=m,d=n,v=v,shared=both,p=proba[m]))
        status = 'missing' if empty else ('shared' if overlap else 'intact')
        record = dict(**tag,status=status,empty=empty,overlap=overlap,
                      random=chance(list(proba.values())))
        for arm in METHODS:
            codes = []
            cases = [(m,j) for m,j in d[arm+'_cases'][idx] if m>=0]
            for m,j in cases:
                code,y = test(theta,m,j)
                attempts.append(dict(**tag,arm=arm,m=m,j=j,failure=code,
                     all_d=y[1,0],all_v=y[1,1],pulse_d=y[2,0],pulse_v=y[2,1]))
                codes.append(code)
            record[arm] = int(any(codes))
            record[arm+'_queries'] = len(cases)
            record[arm+'_launch'] = int(bool(cases))
            if arm=='self':
                record['random_j'] = 1-np.prod([1-proba[m] for m,_ in cases])
        record['vs_random_j'] = record['self']-record['random_j']
        record['vs_linear'] = record['self']-record['linear']
        policies.append(record)


def main():
    policies,attempts,truth = [],[],[]
    for seed in SEEDS_A:
        evaluate(seed,policies,attempts,truth)
    panel = pd.DataFrame(policies)
    panel.to_csv(OUT/'policies.csv',index=False)
    pd.DataFrame(attempts).to_csv(OUT/'trials.csv',index=False)
    pd.DataFrame(truth).to_csv(OUT/'lengths.csv',index=False)
    by,intervals = [],[]
    for label,sub in [('affected',panel[panel.status!='intact']),
                      ('shared',panel[panel.status=='shared']),
                      ('intact',panel[panel.status=='intact'])]:
        if sub.empty:
            continue
        scores = sub.drop(columns=['status','index']).groupby('seed').mean()
        scores['n'] = sub.groupby('seed').size()
        by.append(scores.assign(group=label).reset_index())
        cols = list(METHODS)+['random','random_j','vs_random_j','vs_linear']
        if label=='intact':
            cols = [k+'_launch' for k in METHODS]
        for col in cols:
            x = scores[col]
            w = x.sem()*student.ppf(.975,len(x)-1) if len(x)>1 else np.nan
            intervals.append(dict(group=label,lines=len(x),cases=len(sub),metric=col,
                         mean=x.mean(),lower=x.mean()-w,upper=x.mean()+w))
    pd.concat(by,ignore_index=True).to_csv(OUT/'lines.csv',index=False)
    ci = pd.DataFrame(intervals)
    ci.to_csv(OUT/'intervals.csv',index=False)
    print(ci.to_string(index=False))
    shared = ci[ci.group=='shared'].set_index('metric')
    eligible = not shared.empty and shared.loc['self','lines']>=3
    print('targeting',bool(eligible and shared.loc['self','mean']>=.8 and
                           shared.loc['vs_random_j','lower']>0))
    print('neural advantage',bool(eligible and shared.loc['vs_linear','lower']>0))


if __name__=='__main__':
    main()
