"""Post-hoc witnesses only. No updates of the evaluated programs or scores."""
import pandas as pd
from run57 import A,B55,read,np,g,profile,hidden

cases = pd.read_csv(A/'results/cases.csv')
out = []
for r in cases.query('group=="hidden" and learned_hit==0').itertuples():
    d = read(A/f'artifacts/generator_{r.seed}.zip')[1]
    i, = np.flatnonzero(d['indices']==r.index)
    old = d['old'][i]
    z = read(B55/f'artifacts/recovery_{r.seed}.zip')[1]['pool'][r.index]
    table = g.predict(profile(z),hidden(r.seed),False)[0]
    bad = np.array(list(map(int,r.sizes.split())))
    forecast = bad[table[bad,2]>0]
    possible = np.any(np.abs(old[:,None]-bad)<=8)
    if not possible:
        reason = 'range'
    elif not len(forecast):
        reason = 'forecast'
    else:
        # Construct an explicit legal parameter vector that moves just the
        # first source to 8. This witness uses the disclosed target.
        assert 8 in forecast and 8<old[0]<=16
        p = np.zeros((1,g.DIM))
        p[0,0] = 280
        p[0,8] = -10*(old[0]+.5-36)
        p[0,16] = np.arctanh((old[0]-8-.01)/8)/2
        p[0,24] = -p[0,16]
        assert np.array_equal(g.generate(p,old)[0],np.r_[8,old[1:]])
        reason = 'search'
    out.append(dict(seed=r.seed,index=r.index,sizes=r.sizes,min_source=old.min(),
                    predicted_risk8=table[8,2],wide_hit=r.wide_hit,reason=reason))
frame = pd.DataFrame(out)
frame.to_csv(A/'results/misses.csv',index=False)
print(frame.to_string(index=False))
