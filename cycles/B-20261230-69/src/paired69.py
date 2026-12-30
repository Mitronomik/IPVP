"""Descriptive causal comparison of issuance in switch and matched no-switch worlds."""
import pandas as pd
from train69 import ROOT,STORE,HOLD,RUNS,LAWS,np,read,T
OUT = ROOT/'results'


def compare():
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            lag = np.arange(T)[None,:]-out['switch'][:,None]
            for k in RUNS:
                for world,baseline in [('fall','good'),('rise','bad')]:
                    pre = f'{k}_{world}_agent__'
                    q = out[pre+'used']
                    give = out[pre+'give']
                    control = out[f'{k}_{baseline}_agent__give']
                    first = np.where((lag>=0)&(q>0),lag,T).min(1)
                    assert (give[lag<first[:,None]]==control[lag<first[:,None]]).all()
                    for age in range(-1,7):
                        ix = lag==age
                        rows.append(dict(line=line,run=k,law=law,world=world,lag=age,
                                checked=(first<=age).mean(),give=give[ix].mean(),
                                matched=control[ix].mean(),different=(give[ix]!=control[ix]).mean()))
    d = pd.DataFrame(rows)
    t = d.groupby(['run','world','lag'])[['checked','give','matched','different']].mean()
    t.to_csv(OUT/'paired.csv')
    print(t.loc[662].round(4).to_string())


if __name__=='__main__':
    compare()
