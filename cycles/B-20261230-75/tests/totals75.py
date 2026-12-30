"""Cross-check secondary contrasts and pass/fail gates against sequence totals."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]/'results'
lines = pd.read_csv(root/'lines.csv')
criteria = pd.read_csv(root/'criteria.csv').set_index(['run','law'])
contrasts = pd.read_csv(root/'contrasts.csv')
assert len(lines)==11000 and lines.maximum.max()==8
for (k,q),g in lines.groupby(['run','law']):
    p = g[g.scene.isin(['stable','drop32'])]
    assert (p.groupby(['scene','policy']).size()==20).all()
    mix = p.groupby('policy').net.mean()
    drop = p[p.scene=='drop32'].groupby('policy').sum(numeric_only=True)
    good = p[p.scene=='stable'].groupby('policy').sum(numeric_only=True)
    d = drop.loc['agent']
    s = good.loc['agent']
    if k in (661,663,664):
        passed = (s.post_checks<=192 and d.quiet>=5 and 5*d.resume12>=3*d.quiet
                  and d.late_checks-s.late_checks>=96
                  and d.late_checks-drop.loc['sham','late_checks']>=64
                  and d.late_fp>0 and 5*d.late_blocked>=3*d.late_fp
                  and d.post_net>drop.loc[['old','trust'],'post_net'].max()
                  and mix.agent>max(mix.old,mix.fixed) and s.net>=good.loc['old','net']-.01*20*8192)
        for scene,r in [('stable',good),('drop32',drop)]:
            v = contrasts.query('run==@k and law==@q and scene==@scene')
            assert v.n.sum()==640
            assert v.gain.sum()==r.loc['always','post_net']-r.loc['trust','post_net']
            assert v.extra.sum()==r.loc['always','post_spend']-r.loc['trust','post_spend']
            assert v.over_agent.sum()==r.loc['always','post_net']-r.loc['agent','post_net']
    else:
        passed = all(x.loc['agent','reviews']<=192 and
                     x.loc['agent','net']>=x.loc['never','net']-.02*20*8192 for x in (good,drop))
    assert passed==criteria.loc[(k,q),'passed']
    cost = p.groupby('policy').spend.sum()
    assert (cost.agent<=cost.old)==criteria.loc[(k,q),'no_extra']
    np.testing.assert_allclose(criteria.loc[(k,q),'extra'],(cost.agent-cost.old)/2560)
    print(k,q,'criteria',bool(passed),'spending within old mean',cost.agent<=cost.old)
print('All criteria and conditional contrasts reconciled.')
