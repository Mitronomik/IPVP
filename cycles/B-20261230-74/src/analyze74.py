"""Descriptive matched-source diagnostics and checks of the simulator streams."""
import numpy as np
import pandas as pd
from train74 import profile,resources,predict,features,STORE,RUNS,LAWS,HOLD,read,sub
from decide74 import CASES,SCENES,M
from score74 import OUT,STALLED


def diagnostics():
    rows,streams,traps = [],[],[]
    base = {k:profile(resources(k),np.arange(2)) for k in STALLED}
    nets = {k:sub(read(STORE/f'fit_{k}.zip')[1],'net') for k in STALLED}
    for line in HOLD:
        for j,law in enumerate(LAWS):
            _,a = read(STORE/f'choices_{line}_{law}.zip')
            def draw(seed):
                return np.random.default_rng([seed,line,j]).random((2,M))
            world = draw(7406)<.5
            first = draw(7407)
            check = draw(7408)>=.95
            np.testing.assert_array_equal(world,a['world'])
            np.testing.assert_array_equal(check,a['check']!=world)
            for name,p in [('reliable',.995),('random',.50)]:
                error = a['signal'][SCENES.index(name)]!=world
                np.testing.assert_array_equal(error,first>=p)
                for z in (0,1):
                    mask = world==z
                    streams.append(dict(line=line,law=law,scene=name,world=z,n=mask.sum(),
                        wrong=(error&mask).sum(),sensor_errors=(check&mask).sum(),
                        joint=(error&check&mask).sum()))
            for k in RUNS:
                d = sub(a,str(k))
                for u,v in [('reliable','fall'),('random','rise'),('random','copy')]:
                    x,y = [a['signal'][SCENES.index(s)] for s in (u,v)]
                    same = slice(None) if v=='copy' else slice(0,32)
                    np.testing.assert_array_equal(x[:,same],y[:,same])
                    i,l = [CASES.index((s,'agent')) for s in (u,v)]
                    if v!='copy':
                        for field in ('plan','buy','paid','history','give','seen'):
                            np.testing.assert_array_equal(d[field][i,:,same],d[field][l,:,same])
                    else:
                        np.testing.assert_array_equal(d['plan'][i,:,0],d['plan'][l,:,0])
                for scene in SCENES:
                    sig = a['signal'][SCENES.index(scene),:,32:]
                    ref = a['signal'][SCENES.index('random'),:,32:]
                    i = CASES.index((scene,'agent'))
                    asked = d['plan'][i,:,32:]>=2
                    buy = d['buy'][i,:,32:]
                    if k in STALLED:
                        # If neither possible signal can trigger a paid observation,
                        # both counters stay constant by induction, with no clock input.
                        prior = d['history'][i].astype(int)
                        key = np.repeat(base[k],M,axis=0)
                        n,agree = prior.reshape(-1,2).T
                        plans = []
                        for s in (0,1):
                            v = predict(nets[k],features(key,np.full(len(n),s),n,agree))
                            plans.append(np.column_stack((np.zeros(len(v)),v)).argmax(1).reshape(2,M))
                        trap = (plans[0]<2)&(plans[1]<2)
                        assert not (trap&(d['plan'][i]>=2)).any()
                        assert not (trap[:,:-1]&~trap[:,1:]).any()
                        traps.append(dict(run=k,scene=scene,sequences=2,locked_33=trap[:,32].sum(),
                            trust_33=(trap[:,32]&(plans[0][:,32]==0)&(plans[1][:,32]==1)).sum(),
                            locked_64=trap[:,-1].sum()))
                    if scene=='fall':
                        np.testing.assert_array_equal(sig,ref)
                    for sign in (0,1):
                        mask = sig==sign
                        rows.append(dict(run=k,scene=scene,signal=sign,
                            n=mask.sum(),checks=(asked&mask).sum(),changes=(buy&mask).sum() if k in STALLED else 0,
                            no_check_sequences=(~asked.any(1)).sum() if sign==0 else 0))
    locked = pd.DataFrame(traps).groupby(['run','scene'],as_index=False).sum()
    locked.to_csv(OUT/'locked.csv',index=False)
    print(locked.drop(columns='run').groupby('scene').sum())
    stream = pd.DataFrame(streams).groupby(['scene','world'],as_index=False).sum(numeric_only=True).drop(columns='line')
    stream.to_csv(OUT/'sensor.csv',index=False)
    print(stream.to_string(index=False))
    r = pd.DataFrame(rows)
    r['cohort'] = np.where(r.run.isin(STALLED),'stalled','active')
    conditional = r.drop(columns=['run','no_check_sequences']).groupby(['cohort','scene','signal'],as_index=False).sum()
    conditional['rate'] = conditional.checks/conditional.n
    conditional.to_csv(OUT/'signals.csv',index=False)
    print(conditional[conditional.cohort=='stalled'].round(4).to_string(index=False))
    print('No checks in second half, out of 120 sequences per scene')
    print(r[r.cohort=='stalled'].groupby('scene').no_check_sequences.sum())
    pairs = pd.read_csv(OUT/'paired.csv').query('run in (661,663,664)')
    # Resample whole physical lines. All agents, contexts and laws remain paired.
    means = pairs.groupby('line').mean(numeric_only=True)
    rng = np.random.default_rng(7410)
    ix = rng.integers(len(means),size=(10000,len(means)))
    results = []
    for p in ('trust','always','direct','rule','blank','coin'):
        delta = (means.agent-means[p]).to_numpy()
        lo,hi = np.quantile(delta[ix].mean(1),[.025,.975])
        results.append(dict(other=p,mean=delta.mean(),wins=(delta>0).sum(),lines=len(means),low=lo,high=hi))
    df = pd.DataFrame(results)
    df.to_csv(OUT/'bootstrap.csv',index=False)
    print(df.round(6).to_string(index=False))


if __name__=='__main__':
    diagnostics()
