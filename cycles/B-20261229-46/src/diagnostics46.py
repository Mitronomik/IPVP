"""Exploratory attribution of the loss under nonuniform duplication."""
from run46 import M, ROOT, COHORT, read, N, agent
from reference46 import Q, SKEW_Q, G, solve, evaluate, get_policy, kernel
import numpy as np
import pandas as pd

out = ROOT/'results'
records = []
c = agent.FEES[0]
for world,q in [('uniform',Q),('uneven',SKEW_Q)]:
    opt,val,fix = solve(c,q)
    sample = pd.read_csv(out/'outcomes.csv').query("panel=='16'")
    avg = sample[world+'_net'].mean()
    records.append(dict(world=world,trained=avg,retuned_opt=val,
                        fixed_opt=max(fix),fixed_depth=np.argmax(fix),
                        known_m=np.maximum(0,G).mean()))
z = pd.DataFrame(records)
z.to_csv(out/'distribution_shift.csv',index=False,float_format='%.12g')
print(z.to_string(index=False,float_format=lambda x:f'{x:.9f}'))
# Check independent suffix replacement via conditioning only on first block.
# Simulated donors have the same first outcome, preventing an initial cue change.
pairs = []
for r in COHORT:
    seed = int(r['seed'])
    _,d = read(ROOT/f'artifacts/depth_{seed}.zip')
    rng = np.random.default_rng([seed,462])
    ix = np.arange(len(d['hits']))
    for k in range(17):
        take = np.flatnonzero(d['hits'][:,0]==k)
        ix[take] = rng.permutation(take)
    assert np.array_equal(d['hits'][ix,0],d['hits'][:,0])
    original = d['free'][0]
    altered = original[ix]
    assert np.array_equal(original[:,:2],altered[:,:2])
    gain = (d['extra']>=18)*(d['p']-.75)-agent.PRICE
    bought = (original==1).any(1)
    delta = (bought.astype(float)-bought[ix])*gain
    pairs.append(dict(seed=seed,main=r['group']=='main' and r['origin']=='16',
                      changed=(bought!=bought[ix]).mean(),net_loss=delta.mean()))
a = pd.DataFrame(pairs)
a.to_csv(out/'suffix.csv',index=False,float_format='%.12g')
print(a[a.main][['changed','net_loss']].mean())
