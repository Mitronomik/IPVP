"""Derived tables only. Counterfactuals use identical continuations."""
from run45 import ROOT, COHORT, read, N, M, PRICE, FEE
from scipy.stats import t, betabinom
import pandas as pd
import numpy as np

OUT = ROOT/'results'
metrics, gates, transfer, profile = [], [], [], []


def payout(d, a, price=PRICE, fee=FEE, prefix=''):
    p, extra, y = [d[prefix+k][:len(a)] for k in ('p','extra','final')]
    buy, ask = a[:,7].astype(float), a[:,1].astype(float)
    effect = (extra >= 18)*buy
    cost = buy*price + ask*fee
    return (p-.75)*effect-cost, (y.mean(1)/32-.75)*effect-cost


def known(m):
    x = np.arange(18,25)
    return (betabinom.pmf(x,24,3+.75*m,1+.25*m)*(x-18)).sum()/(m+28)


def analyze(row, extension=None):
    h, d = read(ROOT/f"artifacts/origin_{row['seed']}.zip")
    if extension is not None:
        d.update(extension)
    group = 'pilot' if row['group']=='pilot' else row['origin']
    key = dict(panel=group, seed=row['seed'])
    vals = {}
    a = d['cheap'][:2*N]
    for name in ['cheap','no','forced','swap','expensive','futile','edge16','edge32',
                 'mix_free','mix_never','mix_always','all']:
        if name == 'all':
            b = d['no'].copy()
            b[:,7] = 1
        else:
            b = d[name][:2*N] if name=='cheap' else d[name]
        r, y = payout(d,b,.075 if name=='futile' else PRICE,.035 if name=='expensive'
                      else FEE,'mix_' if name.startswith('mix_') else '')
        vals[name] = r.mean()
        vals[name+'_64'] = y.mean()
        if name != 'all':
            vals[name+'_ask'] = b[:,1].mean()
            vals[name+'_buy'] = b[:,7].mean()
        if not name.startswith('mix_'):
            for tag, sl in [('I',slice(0,N)),('D',slice(N,2*N))]:
                for field, ix in [('ask',1),('buy',7),('risk0',4),('risk1',6),
                                  ('gross0',3),('gross1',5),('check_value',0)]:
                    if name != 'all':
                        vals[name+'_'+tag+'_'+field] = b[sl,ix].astype(float).mean()
                vals[name+'_'+tag+'_net'] = r[sl].mean()
    for left,right in [('cheap','no'),('cheap','swap'),('cheap','all'),('cheap','forced'),
                       ('mix_free','mix_always'),('mix_free','mix_never')]:
        for suffix in ('','_64'):
            vals[left+'_vs_'+right+suffix] = vals[left+suffix]-vals[right+suffix]
    for tag,sl in [('I',slice(0,N)),('D',slice(N,2*N))]:
        vals[tag+'_risk_delta'] = vals['cheap_'+tag+'_risk1']-vals['cheap_'+tag+'_risk0']
        vals[tag+'_risk_true'] = np.mean((d['p'][sl]-.75)**2)
    twin = np.array_equal(a[:N,[0,1,3,4]],a[N:,[0,1,3,4]])
    zero = d['hits'][N:2*N] == 0
    vals['D_zero_n'] = zero.sum()
    vals['D_zero_ask_n'] = a[N:,1][zero].sum()
    vals['D_zero_buy_n'] = a[N:,7][zero].sum()
    vals['D_zero_audited_buy_n'] = a[N:,7][zero & (a[N:,1]==1)].sum()
    vals['D_hit_audited_n'] = a[N:,1][~zero].sum()
    vals['D_hit_audited_buy_n'] = a[N:,7][~zero & (a[N:,1]==1)].sum()
    vals['D_unbought_n'] = (a[N:,7]==0).sum()
    vals['D_bought_n'] = a[N:,7].sum()
    vals['I_bought_n'] = a[:N,7].sum()
    vals['twins_ask_n'] = a[:N,1].sum()
    gate = dict(twin=twin, ambiguous=vals['cheap_ask']>=.8,
                clear_I=vals['edge16_I_ask']<=.2, clear_D=vals['edge32_D_ask']<=.2,
                costly=vals['expensive_ask']<=.1, futile=vals['futile_ask']<=.1,
                buy_D=vals['cheap_D_buy']>=.85, skip_I=vals['cheap_I_buy']<=.15,
                risk_D=vals['D_risk_delta']>0, risk_I=vals['I_risk_delta']<0,
                beats_no=vals['cheap_vs_no']>0, beats_all=vals['cheap_vs_all']>0,
                positive=vals['cheap']>0, swap=vals['cheap_vs_swap']>=.01,
                beats_forced_mix=vals['mix_free_vs_mix_always']>0)
    gates.append(dict(**key, **gate, passed=all(gate.values())))
    metrics.append(dict(**key, **vals))
    net, y = payout(d,d['cheap'])
    for i,m in enumerate(M):
        sl = slice(i*N,(i+1)*N)
        gross = known(m)
        transfer.append(dict(**key, m=m, ask=d['cheap'][sl,1].mean(),
            buy=d['cheap'][sl,7].mean(), any_hit=(d['hits'][sl]>0).mean(),
            risk=d['cheap'][sl,6].mean(), risk_true=.1875/(m+5), gross=gross,
            net=net[sl].mean(), net64=y[sl].mean(), known_m_net=max(gross-PRICE,0)))
    j = 48-d['mix_groups'][:,0]
    for k in np.unique(j):
        take = j==k
        b = d['mix_free'][take]
        profile.append(dict(**key,j=k,n=len(b),asked=b[:,1].sum(),bought=b[:,7].sum(),
                            copies=(d['mix_m'][take]==4).sum()))


if __name__ == '__main__':
    for row in COHORT:
        analyze(row)
    for name,rows in [('criteria',gates),('outcomes',metrics),('transfer',transfer),('profile',profile)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g')
    intervals = []
    for name, rows, keys in [('outcomes',metrics,['panel']),('transfer',transfer,['panel','m'])]:
        for group, part in pd.DataFrame(rows).groupby(keys):
            for k in part.columns:
                if k in keys+['seed']:
                    continue
                x = part[k].astype(float)
                mean = x.mean()
                rad = t.ppf(.975,len(x)-1)*x.sem()
                intervals.append(dict(table=name,**dict(zip(keys,group)),metric=k,n=len(x),
                                      mean=mean,lo=mean-rad,hi=mean+rad))
    pd.DataFrame(intervals).to_csv(OUT/'intervals.csv',index=False,float_format='%.10g')
    print(pd.DataFrame(gates).drop(columns='seed').groupby('panel').sum().T)
    print('Primary count:',sum(g['passed'] for g in gates if g['panel']=='16'),'/ 13')
