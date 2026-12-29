"""Exploratory fee sensitivity after seeing B45A. No refit."""
from run45a import PANEL, read, ROOT
from run45 import restore, agent, PRICE, N
import pandas as pd
import numpy as np
from scipy.stats import t

rows = []
for r in PANEL:
    seed = int(r['seed'])
    _, d = read(ROOT/f'artifacts/origin_{seed}.zip')
    for mode in ('origin','natural','gap'):
        _, w = read(ROOT/f'artifacts/{mode}_{seed}.zip')
        nets = restore(w)
        g, hits = d['groups'][:2*N], d['hits'][:2*N]
        val = w['cheap'][:2*N,0].astype(float)
        no = w['no'][:,7].astype(float)
        gross = (d['p'][:2*N]-.75)*(d['extra'][:2*N]>=18)-PRICE
        post = w['forced'][:,7].astype(float)
        for i in range(16):
            cost = i/1000
            ask = val>cost
            if i in (2,5):
                a = agent.act(nets, g, PRICE, cost, lambda ix:hits[ix])
                assert np.array_equal(a[:,1],ask)
                assert np.array_equal(a[:,7],np.where(ask,post,no))
            free = np.where(ask,post*gross-cost,no*gross)
            rows.append(dict(mode=mode,seed=seed,fee=cost,ask=ask.mean(),net=free.mean(),
                advantage=(free-no*gross).mean(),always=(post*gross-cost).mean(),
                always_advantage=((post-no)*gross-cost).mean()))
x = pd.DataFrame(rows)
x.to_csv(ROOT/'results/prices.csv',index=False,float_format='%.10g')
a = x[x.fee==.005].groupby('mode')
print(a.mean(numeric_only=True).drop(columns=['fee','seed']).T)
print('95% half-width of always_advantage at 0.005')
print(a.always_advantage.sem()*t.ppf(.975,12))
