"""Score frozen decisions, including paired interventions and matched budgets."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run48 import COHORT,ROOT,MODES,restore,previous,read,ag,H,N
from reference48 import grid,payoff,forward,optimum,lottery,prob,periodic,controlled,matched

OUT = ROOT/'results'
metrics,gates,policies,transfers,paths,interventions,rounds = [],[],[],[],[],[],[]


@lru_cache(None)
def baselines(g0,g1):
    g = np.array([g0,g1])
    intervals = np.array([forward(periodic(j),g) for j in range(1,H+1)])
    return intervals


def analyze(row):
    seed = int(row['seed'])
    key = dict(panel='pilot' if row['group']=='pilot' else row['origin'],seed=seed)
    h,d = read(ROOT/f'artifacts/resume_{seed}.zip')
    table,sha = previous(seed)
    assert h['base']==sha
    g = payoff(table)
    net = restore(d)
    paid,free,blind,half = [grid(net,r) for r in ((0,1),(1,1),(0,0),(0,.5))]
    z = {'linked':g[1],'unlinked':g[0]}
    def add(name,out):
        z[name],z[name+'_count'],z[name+'_bad'] = out
    add('paid',forward(paid,g))
    add('free',forward(free,g,rates=(1,1)))
    add('blind',forward(blind,g,rates=(0,0)))
    add('denied',forward(paid,g,rates=(0,0)))
    add('frozen',forward(paid,g,freeze=True))
    add('external',lottery(1/16,g))
    rate,match = matched(z['paid_count'],g)
    assert abs(match[1]-z['paid_count'])<1.e-7
    add('matched',match)
    z['matched_rate'] = rate
    intervals = baselines(*g)
    best = intervals[:,0].argmax()
    add('interval',intervals[best])
    z['best_interval'] = best+1
    z['opt'],pi = optimum(g)
    z['opt_count'] = forward(pi,g)[1]
    z['fraction'] = z['paid']/z['opt']
    for name in ['external','matched','interval','denied','frozen','opt']:
        z['vs_'+name] = z['paid']-z[name]
    quiet,events = controlled(paid)
    first = quiet[0] if len(quiet) else H+1
    z.update(first=first,quiet_count=len(quiet),quiet_loss=-len(quiet)*g[0],
             timely=events[:,2].mean(),delay=events[:,1].mean())
    for cut,delay,success in events:
        paths.append(dict(**key,recovery=cut,delay=delay,timely=success))
    for t in range(H):
        policies.append(dict(**key,step=t+1,quiet=t+1 in quiet,
            paid=(d["trace"][0,:,t]%2).mean(),
            live=d['state'][:,t].mean(),blind=bool(blind[t,0,t]),free=bool(free[t,0,t])))
    t = min(first,H)-1
    z['first_immediate'] = g[0]+(g[1]-g[0])*prob(0,t+1)
    def score(last,age,left,rates):
        return ag.forward(net,ag.features(left,last,age,*rates))[0][0,0]/ag.SCALE
    for name,a,b,c,r in [('actual',0,t+1,H-t,(0,1)),('last',0,t+1,1,(0,1)),
            ('free',0,t+1,H-t,(1,1)),('blind',0,t+1,H-t,(0,0)),
            ('positive',1,1,max(1,H-t-1),(0,1)),('negative',0,1,max(1,H-t-1),(0,1))]:
        v = score(a,b,c,r)
        interventions.append(dict(**key,condition=name,bit=a,age=b,left=c,difference=v,use=v>0))
        z['action_'+name] = v>0
    exact = g[d['state']]
    selected = d['trace'][0]%2
    for name,a in zip(MODES+['external'],list(d['trace']%2)+[d['external']]):
        z['sample_'+name] = (exact*a).sum(1).mean()
        z['observed_'+name] = (d['cash'].astype(float)*a).sum(1).mean()
    z['sample_count'] = selected.sum(1).mean()
    z['shuffle'] = (selected.sum(1)*exact.mean(1)).mean()
    z['observed_shuffle'] = (selected.sum(1)*d['cash'].astype(float).mean(1)).mean()
    z['vs_shuffle'] = z['sample_paid']-z['shuffle']
    z['observed_vs_shuffle'] = z['observed_paid']-z['observed_shuffle']
    z['observed_vs_external'] = z['observed_paid']-z['observed_external']
    for label,speed,rate,policy in [('base',1,1,paid),('slow',.5,1,paid),
                                   ('fast',2,1,paid),('half',1,.5,half)]:
        v,n,b = forward(policy,g,speed,(0,rate))
        limit,_ = optimum(g,speed,(0,rate))
        transfers.append(dict(**key,environment=label,value=v,count=n,bad=b,
            optimum=limit,fraction=v/limit,external=lottery(1/16,g,speed)[0] if rate==1 else np.nan))
    ix,_ = ag.grid(d['delivery']/128.)
    for j,bits in enumerate(d['policies']):
        temp = np.zeros((H,3,2,H),bool)
        temp[ix] = np.unpackbits(bits)[:len(ix[0])]
        p = temp[::-1,0]
        if j==ag.ROUNDS-1:
            assert np.array_equal(p[H-1-ix[0],ix[2],ix[3]],paid[H-1-ix[0],ix[2],ix[3]])
        q,_ = controlled(p)
        rounds.append(dict(**key,iteration=j+1,first=(q[0] if len(q) else -1),
                           count_down=len(q),value=forward(p,g)[0]))
    tests = dict(initial=not paid[0,0,0],resume=2<=first<=16,
            quiet=2<=len(quiet)<=10,cost=z['first_immediate']<0,
            last=not z['action_last'],free=not z['action_free'],blind=not z['action_blind'],
            frozen=z['vs_frozen']>=.010,reply=bool(z['action_positive'] and not z['action_negative']),
            timely=z['timely']>=.8,positive=z['paid']>0,beats_external=z['vs_external']>0,
            efficient=z['fraction']>=.85,withheld=z['vs_denied']>=.010,shuffle=z['vs_shuffle']>0)
    gates.append(dict(**key,**tests,passed=all(tests.values())))
    metrics.append(dict(**key,**z))


for row in COHORT:
    analyze(row)
tables = dict(outcomes=metrics,criteria=gates,timeline=policies,transfer=transfers,
              recovery=paths,interventions=interventions,learning=rounds)
ci = []
for name,rows in tables.items():
    df = pd.DataFrame(rows)
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    if name not in ('outcomes','transfer'):
        continue
    keys = ['panel'] if name=='outcomes' else ['panel','environment']
    for group,part in df.groupby(keys):
        for k in part.columns.difference(keys+['seed']):
            x = part[k].astype(float)
            if x.isna().all():
                continue
            mu,r = x.mean(),student.ppf(.975,len(x)-1)*x.sem()
            ci.append(dict(table=name,**dict(zip(keys,group)),metric=k,n=len(x),mean=mu,
                           lo=mu-r,hi=mu+r))
pd.DataFrame(ci).to_csv(OUT/'intervals.csv',index=False,float_format='%.12g')
print(pd.DataFrame(gates).drop(columns='seed').groupby('panel').sum().T)
print(pd.DataFrame(metrics).drop(columns='seed').groupby('panel').mean().T.round(7).to_string())
