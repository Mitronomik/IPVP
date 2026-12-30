"""Exploratory audit of hidden dispersion and residual risk in the primary cohort."""
import pandas as pd
from train67 import ROOT,STORE,HOLD,RUNS,LAWS,np,read,sub

OUT = ROOT/'results'


def collect():
    _,truth = read(STORE/'outcomes.zip')
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        for law in LAWS:
            y = truth[f'{law}_{line}__active']
            for k in RUNS:
                a = sub(out,f'{law}_fresh_{k}')
                p = a['p'][-512:]
                new = a['context'][-512:]
                z = a['a'][-512:]
                for v in (p,new,z):
                    np.testing.assert_array_equal(v[::2],v[1::2])
                keep = a['context_a'][-512:]!=2
                ix = np.flatnonzero(z!=2)
                yield pd.DataFrame(dict(line=line,run=k,law=law,row=ix,old=p[ix],
                    new=new[ix],kept=keep[ix],answer=z[ix],target=y[ix],correct=z[ix]==y[ix]))


def main():
    df = pd.concat(collect(),ignore_index=True)
    df.to_csv(OUT/'lost_claims.csv',index=False)
    rows = []
    for name,g in [('all',df),('kept',df[df.kept]),('withdrawn',df[~df.kept])]:
        for label in ('old','new'):
            p = g[label]
            rows.append(dict(group=name,score=label,n=len(g),mean=p.mean(),acc=g.correct.mean(),
                mae_to_half=(p-.5).abs().mean(),brier=((p-g.correct)**2).mean(),
                low=(p<.25).sum(),high=(p>=.9).sum(),sd=p.std()))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    t.to_csv(OUT/'dispersion.csv',index=False)
    print(df.head(4).to_string(index=False))
    print(df[df.kept].head(2).to_string(index=False))
    m = pd.read_csv(OUT/'lines.csv')
    x = m[m.group=='fresh'].set_index(['run','law','line','policy'])
    result = []
    for arm in ['old','matched','scalar']:
        a = x.xs('context',level='policy')
        b = x.xs(arm,level='policy')
        z = pd.DataFrame(dict(utility_gain=a.utility-b.utility,brier_gain=b.brier-a.brier,
                             errors_avoided=b.errors-a.errors)).reset_index()
        z['comparison'] = arm
        result.append(z)
    gains = pd.concat(result,ignore_index=True)
    gains.to_csv(OUT/'paired.csv',index=False)
    print(gains.groupby('comparison').utility_gain.agg(['mean','min','max',lambda v:(v>0).sum()]))


if __name__=='__main__':
    main()
