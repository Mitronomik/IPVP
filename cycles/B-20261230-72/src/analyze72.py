"""Descriptive post hoc breakdown. These comparisons do not change the tests."""
from train72 import ROOT,STORE,HOLD,RUNS,LAWS,T,SIZE,read,sub,np
from decide72 import CASES,SCENES,PRIMARY
from score72 import STALLED,OUT
import pandas as pd


def group(frame,keys):
    op = {k:'sum' for k in frame.loc[:,'episodes':]}
    op['maximum'] = 'max'
    return frame.groupby(keys,as_index=False).agg(op)


def summary():
    d = pd.read_csv(OUT/'lines.csv')
    d.insert(0,'cohort',np.where(d.run.isin(STALLED),'stalled','active'))
    p = group(d[d.scene.isin(PRIMARY)],['cohort','policy'])
    p['utility'] = p.net/p.episodes/(T*SIZE)
    p['cost'] = p.spend/p.episodes
    p['coverage'] = p.claims/p.episodes/(T*SIZE)
    p['accuracy'] = 1-p.errors/p.claims.replace(0,np.nan)
    p.loc[p.policy!='agent',['pred_wait','pred_now']] = np.nan
    p.to_csv(OUT/'mixture.csv',index=False)
    print(p[['cohort','policy','utility','cost','coverage','accuracy']].round(5).to_string(index=False))
    rows = []
    for line in HOLD:
        for law in LAWS:
            _,out = read(STORE/f'choices_{line}_{law}.zip')
            for k in RUNS:
                a = sub(out,str(k))
                for scene in PRIMARY:
                    # For a fixed policy all episodes without a purchase at t=0
                    # are identical to the skip arm. Check the complementary pair too.
                    r,early,delay = [CASES.index((scene,s)) for s in ('agent','first','skip')]
                    buy = a['when'][r]==0
                    for feature in ('when','seen','give'):
                        v = a[feature]
                        for mask,j in [(buy,early),(~buy,delay)]:
                            np.testing.assert_array_equal(v[r][mask],v[j][mask])
                    for policy in ('agent','mask','cut','prior'):
                        w = a['when'][CASES.index((scene,policy))]
                        rows.append(dict(cohort='stalled' if k in STALLED else 'active',
                            scene=scene,policy=policy,episodes=w.size,
                            **{'round_'+str(t+1):int((w==t).sum()) for t in range(T)},
                            never=int((w<0).sum())))
    g = pd.DataFrame(rows).groupby(['cohort','scene','policy'],as_index=False).sum()
    g.to_csv(OUT/'purchases.csv',index=False)
    print('Matched first-versus-skip branches OK')
    table = pd.read_csv(OUT/'pooled.csv')
    data = []
    for (cohort,scene),frame in table[table.scene.isin(PRIMARY)].groupby(['cohort','scene']):
        f = frame.set_index('policy')
        data.append(dict(cohort=cohort,scene=scene,
            predicted=f.loc['agent','avg_pred_wait']-f.loc['agent','avg_pred_now'],
            actual=(f.loc['skip','net']-f.loc['first','net'])/f.loc['agent','episodes']))
    comparison = pd.DataFrame(data)
    comparison.to_csv(OUT/'waiting.csv',index=False)
    print(comparison.round(4).to_string(index=False))


if __name__=='__main__':
    summary()
