"""Post-freeze exact and sampled scoring. No edits to training artifacts."""
import numpy as np
import pandas as pd
from scipy.stats import t as student
from run46 import ROOT, COHORT, read, N, agent
from reference46 import Q, SKEW_Q, M, T, B, G, solve, evaluate, get_policy, kernel

OUT = ROOT/'results'
records, gates, depths, groups, decisions, simulations = [],[],[],[],[],[]
ref = [solve(c) for c in agent.FEES]


def empirical(d,a,c,prefix=''):
    depth = (a==2).sum(1)
    buy = (a==1).any(1)
    use = buy & (d[prefix+'extra']>=18)
    costs = depth*c+buy*agent.PRICE
    net = use*(d[prefix+'p']-.75)-costs
    net64 = use*(d[prefix+'final']/64.-.75)-costs
    return depth,buy,net,net64


def analyze(row):
    h,d = read(ROOT/f"artifacts/depth_{row['seed']}.zip")
    key = dict(panel='pilot' if row['group']=='pilot' else row['origin'],seed=row['seed'])
    stats = {}
    cheap = agent.FEES[0]
    for j,c in enumerate(agent.FEES):
        pi = get_policy(d,j)
        oracle,best,fixed = ref[j]
        freq,buy,num,net,reach = evaluate(pi,c)
        prob = freq.mean(0)
        assert net.mean()<=best+1e-12
        stats.update({f'blocks{j}':num.mean(),f'net{j}':net.mean(),f'buy{j}':buy.mean(),
                      f'opt{j}':best,f'regret{j}':best-net.mean()})
        for i in range(T+1):
            depths.append(dict(**key,fee=c,depth=i,probability=prob[i],fixed_opt=fixed[i],
                               reached=reach[i].sum(),buy=reach[i][pi[i]==1].sum(),
                               reserve=reach[i][pi[i]==0].sum()))
            for k in np.flatnonzero(reach[i]>0):
                decisions.append(dict(**key,fee=c,depth=i,hits=k,probability=reach[i][k],
                         choice=pi[i][k],oracle=oracle[i][k],packet=d[f't{i}_q'][k,0],
                         more=d[f't{i}_q'][k,j+1] if i<T else ''))
        if j==0:
            swapped = buy.mean()*G.mean()-c*num.mean()
            p2 = prob[2:].sum()
            p3 = prob[3:].sum()
            exact = net.mean()
            stats.update(second=p2,third=p3,sixth=prob[T],third_given_second=p3/p2 if p2 else 0.,
                vs_one=exact-fixed[1],vs_fixed=exact-max(fixed),fraction=exact/best,
                swap=swapped,vs_swap=exact-swapped)
            for i,v in enumerate(prob):
                stats['stop'+str(i)] = v
            # Same first answer. Erase association with the task only in later blocks.
            # Conditional marginal actions stay unchanged. Conditional return changes.
            erased = 0.
            for k,pk in enumerate(kernel(Q).T):
                if pi[0][0]!=2:
                    erased = swapped
                    break
                if pk.sum()==0:
                    continue
                # Conditional probability of eventual purchase given k, computed backwards.
                # val is cached per line below for all counts in the first block.
                if k==0:
                    val = np.broadcast_to((pi[-1]==1).astype(float),(len(M),len(pi[-1])))
                    for i in range(T-1,0,-1):
                        future = np.stack([np.correlate(a,b,'valid') for a,b in zip(val,kernel(Q))])
                        val = np.where(pi[i]==2,future,(pi[i]==1).astype(float))
                erased += (pk @ val[:,k])*(pk @ G)/pk.sum()/len(M)
            if pi[0][0]==2:
                erased -= c*num.mean()
            stats['vs_suffix_swap'] = exact-erased
            stats['suffix_swap'] = erased
            for label,q in [('uniform',Q),('uneven',SKEW_Q)]:
                fd,bu,nu,ne,_ = evaluate(pi,c,q)
                stats[label+'_net'] = ne.mean()
                for r,m in enumerate(M):
                    groups.append(dict(**key,world=label,m=m,collision=q[r],packet_net=G[r],
                        blocks=nu[r],buy=bu[r],net=ne[r],known=max(0,G[r])))
            stats.update(twin_buy=buy[1],twin_blocks=num[1],twin8=net[1],
                         twin32=buy[1]*G[5]-c*num[1])
            stats['twin_mix'] = (stats['twin8']+stats['twin32'])/2
            stats['twin_known'] = (max(0,G[1])+max(0,G[5]))/2
            stats['twin_no_info'] = max(0,(G[1]+G[5])/2)
    sampled = {}
    def score(name,a,c=cheap,prefix=''):
        b,u,n,y = empirical(d,a,c,prefix)
        sampled[name]=(n.mean(),y.mean())
        simulations.append(dict(**key,method=name,blocks=b.mean(),buy=u.mean(),net=n.mean(),
                                net64=y.mean(),second=(b>=2).mean(),third=(b>=3).mean()))
    for j,c in enumerate(agent.FEES):
        score('free'+str(j),d['free'][j],c)
    for i,a in enumerate(d['fixed']):
        score('fixed'+str(i),a)
    score('swap',d['swap'])
    score('skew',d['skew_free'],prefix='skew_')
    score('twins',d['pair_free'],prefix='pair_')
    for ix,k in enumerate(['sample','sample64']):
        stats[k] = sampled['free0'][ix]
        for name in ['fixed0','fixed1','fixed2','fixed6','swap']:
            stats[k+'_vs_'+name] = stats[k]-sampled[name][ix]
    pi = get_policy(d,0)
    z = stats
    gate = dict(start=pi[0][0]==2, one=pi[1][1]==2, zero=pi[1][0]!=2, three=pi[1][3]!=2,
        second=.10<=z['second']<=.60,third=z['third']>=.02,cap=z['sixth']<.10,
        branch=.05<=z['third_given_second']<=.95,beats_one=z['vs_one']>=.00010,
        beats_fixed=z['vs_fixed']>=.00010,efficient=z['fraction']>=.95,
        swap=z['vs_swap']>=.002,price=z['blocks1']<z['blocks0'],skip=z['blocks2']==0)
    records.append(dict(**key,**stats))
    gates.append(dict(**key,**gate,passed=all(gate.values())))


for row in COHORT:
    analyze(row)
tables = dict(outcomes=records,criteria=gates,depths=depths,by_size=groups,
              states=decisions,sampled=simulations)
intervals = []
for name,rows in tables.items():
    df = pd.DataFrame(rows)
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    if name not in ('outcomes','sampled','by_size'):
        continue
    keys = ['panel']+dict(outcomes=[],sampled=['method'],by_size=['world','m'])[name]
    for key,part in df.groupby(keys):
        for k in df.columns.difference(keys+['seed']):
            x = part[k].astype(float)
            mu = x.mean()
            radius = student.ppf(.975,len(x)-1)*x.sem()
            intervals.append(dict(table=name,**dict(zip(keys,key)),metric=k,n=len(x),
                                  mean=mu,lo=mu-radius,hi=mu+radius))
pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.12g')
print(pd.DataFrame(gates).drop(columns='seed').groupby('panel').sum().T)
print(pd.DataFrame(records).drop(columns='seed').groupby('panel').mean().T.round(9).to_string())
