"""Post-hoc provenance. Did this length previously pass in 53A or 54?"""
from fractions import Fraction
import pandas as pd
from run56 import ROOT,B55,SEEDS,read,a
from score56 import ALL,OUT,GROUPS


def state(theta,m):
    left,right,shared = a.counts(a.masks(theta,m))
    return 'empty' if min(left,right)==0 else ('shared' if shared else 'ok')


def main():
    rows,remaining = [],[]
    for seed in SEEDS:
        _,history = read(B55/f'artifacts/recovery_{seed}.zip')
        _,d = read(ROOT/f'artifacts/tester_{seed}.zip')
        for m in ALL:
            prior,current,base,new = [state(theta,m) for theta in
                 (history['past'],history['current'],d['start'],d['self_final'])]
            left,right = a.masks(d['self_final'],m)
            for j,shared in enumerate(left & right):
                if shared:
                    remaining.append(dict(seed=seed,m=m,j=j,coordinate=str(Fraction(2*j+1,2*m))))
            rows.append(dict(seed=seed,m=m,group=next(k for k,v in GROUPS.items() if m in v),
                           b53a=prior,b54=current,b55a=base,b56=new,
                           prior_pass=int(prior=='ok' or current=='ok'),
                           repaired=int(base!='ok' and new=='ok'),
                           introduced=int(base=='ok' and new!='ok')))
    pd.DataFrame(remaining).to_csv(OUT/'remaining.csv',index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT/'history.csv',index=False)
    print(frame[frame.b55a!='ok'].groupby(['group','prior_pass','b55a']).size())
    print(frame[frame.b55a!='ok'].groupby('seed').prior_pass.agg(['sum','size']))
    print(frame[frame.b55a!='ok'].groupby(['b53a','b54','b55a']).size())
    print(frame[['repaired','introduced']].sum())


if __name__=='__main__':
    main()
