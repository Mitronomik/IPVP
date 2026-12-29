"""Exploratory decomposition after B51A. Counterfactual upper bounds only."""
import numpy as np
import pandas as pd
from partial51 import draw,rewards,H
from run51 import ROOT,read,ai,restore
from score51 import OUT,true_gain,PRICE


def main():
    df = pd.read_csv(OUT/'partial.csv')
    rows = []
    for seed,frame in df.groupby('seed'):
        _,d = read(ROOT/f'artifacts/audit_{seed}.zip')
        nets,g,gt = restore(d),d['g'],true_gain(seed)
        for row in frame.itertuples():
            n = row.n
            ids,k = draw(seed,n)
            old,new = d['actions'][:,ids]
            buy,_ = ai.purchase(nets,g,old,new,k,np.full_like(k,n),np.full_like(k,H))
            delta = rewards(n,nets,g,gt)[2]
            effect = np.where(old!=new,delta[k],-PRICE)
            gain = (effect*buy).sum(1).mean()
            assert abs(gain-row.gain)<1e-12
            filtered = (np.maximum(effect,0)*buy).sum(1).mean()
            lost = filtered-gain
            missed = row.best_selection-filtered
            assert min(lost,missed)>-1e-12
            rows.append(dict(panel=row.panel,seed=seed,n=n,actual=gain,
                filtered=filtered,best_selection=row.best_selection,
                unprofitable=lost,missed=missed,
                costly_blocks=(buy&(effect<0)).sum(1).mean()))
    a = pd.DataFrame(rows)
    a.to_csv(OUT/'diagnosis.csv',index=False)
    m = a.query("panel=='main16'").drop(columns=['seed','panel'])
    print(m.groupby('n').mean().round(7).to_string())
    print(m.mean().to_string())


if __name__=='__main__':
    main()
