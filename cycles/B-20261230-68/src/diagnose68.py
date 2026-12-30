"""Exploratory analysis. Vary only the number of positive outcomes in a full audit."""
import pandas as pd
from train68 import (np,ROOT,STORE,HOLD,RUNS,LAWS,read,sub,load,frozen,features,CAP)
from decide68 import learners,predict,BLOCKS

OUT = ROOT/'results'


def main():
    models = load()
    trained = learners()
    curve,seen = [],[]
    for line in HOLD:
        _,out = read(STORE/f'choices_{line}.zip')
        for law in LAWS:
            env = sub(out,law)
            for k in RUNS:
                critic,judge,_ = trained[k]
                a = frozen(env['bits'],env['counts'][1]/6-1,models[k],critic)
                d = sub(out,f'{law}_{k}_noise')
                x = features(a)[env['future']]
                z = d['reopen']
                assert (d['code']>=0).all() and (d['route']==2).all()
                for n in range(CAP+1):
                    fake = np.tile((np.arange(CAP)<n).astype('i1'),(BLOCKS,1))
                    p,go = predict(x,z,fake,d['frac'],judge)
                    curve.append(dict(line=line,run=k,law=law,hits=n,n=z.sum(),
                                      restored=go.sum(),sum_p=p[z].sum()))
                for world in ('clean','noise','blind'):
                    v = sub(out,f'{law}_{k}_{world}')
                    for i in range(BLOCKS):
                        seen.append(dict(line=line,run=k,law=law,episode=i,world=world,
                            eligible=v['past_mask'][i].sum(),route=v['route'][i],
                            audits=(v['code'][i]>=0).sum(),hits=(v['code'][i]>0).sum(),
                            n=v['reopen'][i].sum(),restored=v['agent'][i].sum()))
    t = pd.DataFrame(curve)
    t.to_csv(OUT/'intervention.csv',index=False)
    m = t.groupby('hits')[['n','restored','sum_p']].sum()
    print(m.assign(rate=m.restored/m.n,forecast=m.sum_p/m.n))
    d = pd.DataFrame(seen)
    d.to_csv(OUT/'audit_cases.csv',index=False)
    print(d.groupby('world')[['audits','hits','n','restored']].sum())
    print(d[(d.world=='blind')].groupby('hits')[['n','restored']].sum())
    print(d[d.world=='clean'].groupby('route').agg(size=('line','size'),
                                    nonempty=('audits',lambda v:(v>0).sum())))


if __name__=='__main__':
    main()
