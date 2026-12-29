"""B49A. Change only the placeholder of an empty register. No optimization."""
import numpy as np
import pandas as pd
from run49 import ROOT,ag,read,restore,COHORT,TAGS
from reference49 import policy,integrate,true_gain,reference
from score49 import OUT,panel


def replace_empty(pi,nets,g,full,h,code):
    x = ag.inputs(0,0,full)
    x[0,0] = 2*code-1
    pred = ag.forecast(nets[0],x)
    diff = ag.forward(nets[1],ag.probe_inputs(x,0,h))[0][:,0]
    act = np.where(diff>0,2,ag.apply(pred,g).astype(int))
    if code==.5:
        for a,b in zip((act,pred,diff),pi[0],strict=True):
            np.testing.assert_array_equal(a,b)
    return [(act,pred,diff)]+pi[1:]


def main():
    rows = []
    baseline = pd.read_csv(OUT/'exact.csv')
    for row in COHORT:
        seed = int(row['seed'])
        _,d = read(ROOT/f'artifacts/evidence_{seed}.zip')
        g = true_gain(seed)
        optimum = reference(g,0,0,16)['optimal']
        for tag in TAGS:
            full = tag=='full'
            nets = restore(d,tag)
            start = {h:policy(nets,d['gain'],full,0,0,h) for h in (1,16)}
            for code in (0.,.5,1.):
                short,pi = [replace_empty(start[h],nets,d['gain'],full,h,code) for h in (1,16)]
                r = integrate(pi,g,0,0,16)
                s = integrate(short,g,0,0,1)
                if code==.5:
                    expected = baseline.query('seed==@seed and agent==@tag and n==0 and h==16').iloc[0]
                    for name,v in r.items():
                        assert abs(expected[name]-v)<1e-12
                known = policy(nets,d['gain'],full,int(code*100),100,16)[0][0][0]
                if not full:
                    assert r['first']==known
                rows.append(dict(panel=panel(row),seed=seed,agent=tag,code=code,**r,
                    known=known,short=s['first'],short_net=s['net'],ratio=r['net']/optimum,
                    low=integrate(pi,g,0,0,16,.1)['use'],high=integrate(pi,g,0,0,16,.9)['use'],
                    passed=int(r['first']==2 and r['net']>=.85*optimum and s['first']==0)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/'encoding.csv',index=False)
    print(df.query('code!=.5').groupby(['panel','agent','seed']).passed.min().groupby(level=[0,1]).sum())
    a = df.query("panel=='main16'")
    print(a.groupby(['agent','code'])[['forecast','net','probes','ratio','low','high']].mean())
    print(a.groupby(['agent','code','first','known','short','passed']).size())


if __name__=='__main__':
    main()
