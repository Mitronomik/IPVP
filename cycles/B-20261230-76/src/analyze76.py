"""Descriptive analysis. No changes to the protocol or fitted policies."""
import pandas as pd
from train76 import np,OUT,RUNS,STORE,read,N
from decide76 import SCENES,PRIMARY,BOUND

d = pd.read_csv(OUT/'runs.csv')
end = d.query("window=='end' and who.str.startswith('net')",engine='python').set_index(['who','scene'])
cross = []
for k in RUNS:
    z = end.loc['net'+str(k)]
    a,b = z.share_a,z.plus
    cross.append(dict(run=k,source_on_plus_0=b.source-b.stable,source_on_plus_1=b.both-b.price,
                      price_on_a_0=a.price-a.stable,price_on_a_1=a.both-a.source))
cross = pd.DataFrame(cross)
print(cross.round(5).to_string(index=False))
cross.to_csv(OUT/'cross.csv',index=False)
rows,spreads = [],[]
rng = np.random.default_rng(7605)
ix = rng.integers(N,size=(10000,N))
for sc in SCENES:
    meta,r = read(STORE/f'{sc}.zip')
    a = r['a'][:8]
    loss = r['loss'].sum(-1)
    oracle = r['a'][meta['names'].index('oracle')]
    correct = a==oracle
    start = BOUND[sc]
    phases = [(start,64,'change')] if sc!='restore' else [(20,44,'change'),(44,64,'return')]
    for j,last,phase in phases:
        rate = correct[:,j:last].mean((0,2))
        seq = np.flatnonzero((rate[2:]>=.6)&(rate[1:-1]>=.6)&(rate[:-2]>=.6))
        rows.append(dict(scene=sc,phase=phase,first_step=j+1,first6=rate[:6].mean(),
            last6=rate[-6:].mean(),last=rate[-1],
            delay_3_at_60=int(seq[0])+1 if len(seq) else None))
    for label,sl in [('post',slice(32,None)),('end',slice(48,None))]:
        for tag,x in [('source',(a<2)),('plus',a%2),('optimal',correct),
                      ('vs_rule',loss[:8]-loss[-1])]:
            line = x[:,sl].mean((0,1))
            lo,hi = np.quantile(line[ix].mean(1),[.025,.975])
            spreads.append(dict(scene=sc,window=label,measure=tag,mean=line.mean(),low=lo,high=hi))
speed = pd.DataFrame(rows)
speed.to_csv(OUT/'speed.csv',index=False)
print(speed.round(5).to_string(index=False))
pd.DataFrame(spreads).to_csv(OUT/'intervals.csv',index=False)
dec = pd.read_csv(OUT/'decode.csv')
dec.query('t>48').groupby('scene')[['source','price','both']].mean().to_csv(OUT/'readout.csv')
print('Readout, primary end')
print(dec[(dec.t>48)&dec.scene.isin(PRIMARY)][['source','price','both']].mean())
d = pd.read_csv(OUT/'summary.csv')
loss = d[(d.window=='post')&d.scene.isin(PRIMARY)].groupby('strategy')[['loss','expected','opt']].mean()
loss.to_csv(OUT/'mixture.csv')
print(loss.round(6))
print('Improvement vs best constant, %',100*(1-loss.loc['net','loss']/loss.loc['b1','loss']))
print('Improvement vs rule, %',100*(1-loss.loc['net','loss']/loss.loc['rule','loss']))
