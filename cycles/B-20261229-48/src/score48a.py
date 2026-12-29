"""Propagate the exact joint law including previously attempted actions."""
import pandas as pd
from scipy.stats import t as student
from run48a import (ROOT,PANEL,SETTINGS,policies,previous,read,restore,np,R,N,H)
from reference48 import payoff,optimum,forward,UP,DOWN

OUT = ROOT/'results'


def exact(pi,kind,g):
    # Axes: actions tried, hidden condition, recorded condition, age minus 1.
    mass = np.zeros((4,2,2,H+1))
    mass[0,0,0,0] = 1.
    tr = np.array([[1-UP,UP],[DOWN,1-DOWN]])
    count,val = 0.,0.
    for t in range(H):
        start = np.einsum('ij,sikl->sjkl',tr,mass[:,:,:,:t+1])
        mass.fill(0.)
        for seen in range(4):
            for a in range(2):
                flow = start[seen]*(pi[seen,t,:,:t+1]==a)
                next_seen = seen | (1<<a)
                if a:
                    count += flow.sum()
                    val += flow.sum((1,2)).dot(g)
                if R[kind][a]:
                    mass[next_seen,0,0,0] += flow[0].sum()
                    mass[next_seen,1,1,0] += flow[1].sum()
                else:
                    mass[next_seen,:,:,1:t+2] += flow
    assert abs(mass.sum()-1)<1e-10
    return val,count


if __name__=='__main__':
    rows,tests = [],[]
    for row in PANEL:
        seed = int(row['seed'])
        _,d = read(ROOT/f'artifacts/cold_{seed}.zip')
        _,base = read(ROOT/f'artifacts/resume_{seed}.zip')
        g = payoff(previous(seed)[0])
        opt = optimum(g)[0]
        net = restore(base)
        cache,metrics = {},{}
        for i,(kind,prior) in enumerate(SETTINGS):
            pi = policies(net,kind,prior,cache)
            v,n = exact(pi,kind,g)
            if kind in ('fixed','known'):
                assert abs(v-forward(pi[0],g)[0])<1e-10
            a = d['trace'][i]%2
            quiet = a[N]
            use = np.flatnonzero(quiet)
            first = int(use[0]+1) if len(use) else -1
            timely = np.mean([path[cut-1:cut+11].sum()>=2
                              for path,cut in zip(a[N+1:],d['cuts'])])
            rec = dict(seed=seed,kind=kind,prior=prior,first=first,quiet=quiet.sum(),
                timely=timely,net=v,checks=n,fraction=v/opt,
                sampled=(a[:N]*g[d['state']]).sum(1).mean(),
                observed=(a[:N]*d['cash'].astype(float)).sum(1).mean())
            metrics[kind,prior] = rec
            rows.append(rec)
        m = metrics['update',.5]
        y = metrics['fixed',.5]
        blind = metrics['blind',.5]
        gate = dict(wait=2<=m['first']<=16,avoid=blind['quiet']<=1,efficient=m['fraction']>=.8,
                    beats_fixed=m['net']>y['net'],timely=m['timely']>=.8)
        tests.append(dict(seed=seed,**gate,passed=all(gate.values()),delta=m['net']-y['net'],
                          observed_delta=m['observed']-y['observed']))

    df,gt = pd.DataFrame(rows),pd.DataFrame(tests)
    df.to_csv(OUT/'cold.csv',index=False,float_format='%.12g')
    gt.to_csv(OUT/'criteriaA.csv',index=False,float_format='%.12g')
    ci = []
    for (kind,p),part in list(df.groupby(['kind','prior']))+[(('paired',.5),gt)]:
        columns = ['delta','observed_delta'] if kind=='paired' else ['net','checks','observed','timely','fraction']
        for k in columns:
            mu,r = part[k].mean(),student.ppf(.975,12)*part[k].sem()
            ci.append(dict(kind=kind,prior=p,metric=k,mean=mu,lo=mu-r,hi=mu+r))
    pd.DataFrame(ci).to_csv(OUT/'intervalsA.csv',index=False,float_format='%.12g')
    print(gt.to_string(index=False))
    print(gt.passed.sum(),'/ 13')
    summary = df.drop(columns=['seed']).rename(columns={'first':'first_if_used'})
    summary['first_if_used'] = summary['first_if_used'].replace(-1,np.nan)
    summary['ever_used_down'] = summary.quiet>0
    print(summary.groupby(['kind','prior']).mean().round(7).to_string())
