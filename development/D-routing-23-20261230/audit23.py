"""Check D-routing-23 independently using primary trajectories."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp

eq = np.testing.assert_array_equal


def close(a,b):
    if b is None:
        assert a is None
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)


def check_family(table,lines):
    flags = []
    pvals = {}
    assert lines and set(lines)==set(table)
    for key,x in lines.items():
        if np.ptp(x):
            r = ttest_1samp(x,0.)
            lo,hi = r.confidence_interval()
            p = float(r.pvalue)
        else:
            lo = hi = x[0]
            p = float(x[0]==0)
        row = table[key]
        pvals[key] = p
        close([row[k] for k in ('mean','low','high','p')],[x.mean(),lo,hi,p])
        assert row['positive']==(x>0).sum() and row['negative']==(x<0).sum()
        close(row['series'],[a.mean() for a in np.split(x,4)])
    for key,p in pvals.items():
        adjusted = min(1.,max(q*sum(v>=q for v in pvals.values()) for q in pvals.values() if q<=p))
        row = table[key]
        close(row['holm'],adjusted)
        good = adjusted<=.05 and row['low']>0 and min(sorted(row['series'])[1:])>0
        assert row['passed']==good
        flags.append(good)
    return all(flags)


MODES = ['full','h22','threshold','calibrated','rare','clock','nohistory','hold',
         'seed1','seed2','seed3','paced']
WORLDS = ['main','null','last','false','visible','decoy','high','low','quiet','hidden']
EVENT = [4,5,8,9]


def replay(d):
    route = d['route']
    assert route.shape==(128,10,48,12) and np.isin(route,range(5)).all()
    assert not (route[:,:,0]==1).any()
    eq(route[...,7],0)
    eq(route[:,2],route[:,3])
    for i,b in enumerate(d['switch']):
        for a,k,t in [(1,2,47),(1,3,47),(1,4,b),(1,5,b),(8,9,b)]:
            for field in ('loss','route','action','J','diag','cue','alarm','sigma','loc','proposal'):
                eq(d[field][i,a,:t],d[field][i,k,:t])
        for a,k,t in [(2,3,47),(4,5,b),(8,9,b)]:
            for field in ('route','cue','alarm','sigma','loc'):
                eq(d[field][i,a,t],d[field][i,k,t])
    # At t each proposal starts from the actual carried state.
    i,w,m = np.indices((128,10,12))
    active = np.zeros(i.shape,dtype=int)
    stock = np.full(i.shape,16)
    possible = np.empty_like(route,dtype=bool)
    gain = np.empty_like(route,dtype=float)
    changed = np.empty_like(route,dtype=bool)
    for t in range(48):
        actual = route[:,:,t]
        buy = actual>1
        eq(buy[...,5],t%3==0)
        if t%8==0:
            eq(buy[...,4],stock[...,4]>0)
        stock -= buy
        assert stock.min()>=0 and stock[...,11].min()>=15-t//3
        offer = d['proposal'][:,:,t]
        # Add a route axis and evaluate all outcomes before selecting the bill.
        dest = np.where(offer[...,None,:]>0,offer[...,None,:],active[...,None])
        costs = d['loss'][i[...,None],w[...,None],t,dest]+.0006*(np.arange(5)>1)+.00025*(dest!=active[...,None])
        if t==0:
            costs[...,1] = np.inf
        free = np.minimum(costs[...,0],costs[...,1])
        possible[:,:,t] = np.minimum.reduce([costs[...,j] for j in (2,3,4)])<free
        new = dest[i,w,m,actual]
        bill = costs[i,w,m,actual]
        eq(d['action'][:,:,t],new)
        np.testing.assert_allclose(d['J'][:,:,t],bill,rtol=0.,atol=2.e-15)
        changed[:,:,t] = active!=new
        gain[:,:,t] = free-bill
        active = new
    return route>1,changed,gain,possible


def window(d,paid,changed,gain,possible):
    # Gather each event separately and keep the first beneficial action, if any.
    a = {}
    for key in ('stock','first','delay','changes','opportunities','n','useful','feasible',
                'after_paid','after_helpful','pause','paid_at_signal','window','waiting_cost','after_J'):
        a[key] = np.empty((128,4,12))
    for i,s in enumerate(d['switch']):
        for k,w in enumerate(EVENT):
            pos = i,k
            ix = i,w,slice(s,s+6)
            q = paid[ix]
            ok = q&(gain[ix]>0)
            bills = d['J'][ix]
            stock = 16-paid[i,w,:s].sum(0)
            a['stock'][pos] = stock
            a['changes'][pos] = changed[ix].sum(0)
            a['pause'][pos] = paid[i,w,s-4:s].sum(0)==0
            a['paid_at_signal'][pos] = q[0]
            a['n'][pos] = q.sum(0)
            a['after_paid'][pos] = q.sum(0)-q[0]
            a['useful'][pos] = ok.sum(0)
            a['after_helpful'][pos] = ok.sum(0)-ok[0]
            a['opportunities'][pos] = possible[ix].sum(0)
            a['feasible'][pos] = ((stock>q.cumsum(0)-q)&possible[ix]).sum(0)
            a['window'][pos] = bills.mean(0)
            a['after_J'][pos] = bills[1:].mean(0)
            for j in range(12):
                first = next((t for t in range(6) if q[t,j]),6)
                useful = next((t for t in range(6) if ok[t,j]),6)
                a['first'][i,k,j] = first
                a['delay'][i,k,j] = useful
                a['waiting_cost'][i,k,j] = bills[:useful,j].sum()
    return a


def event(a,k,j,s):
    x = {name:v[:,k,j] for name,v in a.items()}
    for key,source in [('mean_first','first'),('mean_delay','delay'),('waiting_cost','waiting_cost'),
                       ('J','window'),('after_J','after_J')]:
        close(s[key],x[source].mean())
    for key,source in [('purchases','n'),('changes','changes'),('after_paid','after_paid'),
                       ('first_at_signal','paid_at_signal'),('helpful','useful'),
                       ('after_helpful','after_helpful'),('pause','pause')]:
        assert s[key]==x[source].sum()
    for key in ('first','delay'):
        eq(s[key+'_counts'],[(x[key]==b).sum() for b in range(7)])
    for key in ('opportunities','feasible'):
        assert s[key]==np.count_nonzero(x[key])
    assert s['no_stock']==(x['stock']==0).sum()
    assert s['any_buy']==np.count_nonzero(x['n'])
    assert s['any_help']==np.count_nonzero(x['useful'])
    assert s['miss']==(x['useful']==0).sum()
    assert s['resume']==np.count_nonzero(x['pause']*x['n'])
    assert s['resume_useful']==np.count_nonzero(x['pause']*x['useful'])
    assert s['repeats']==s['purchases']-s['any_buy']
    assert s['repeated_lines']==(x['n']>1).sum()
    close(s['fees'],.0006*s['purchases']+.00025*s['changes'])


def check(d,v,s):
    eq(d['modes'],MODES)
    eq(d['seeds'],v['seeds'])
    eq(d['switch'],v['switch'])
    paid,changed,gain,possible = replay(d)
    close(v['gain'],gain[...,0])
    eq(v['possible'],possible[...,0])
    J = d['J'].mean(2)
    close(v['J'],J)
    eq(v['spent'],paid.sum(2))
    eq(v['changed'],changed.sum(2))
    no_waste = paid[:,1].sum(1)==0
    final = paid[:,2,-1]
    helped = final&(gain[:,2,-1]>0)
    joint = helped&no_waste
    eq(v['no_waste'],no_waste)
    eq(v['attempt'],final)
    eq(v['helpful'],helped)
    eq(v['joint'],joint)
    eq(v['available'],16-paid[:,2,:47].sum(1))
    eq(v['eligible'],possible[:,2,-1])
    close(v['free_gain'],gain[:,2,-1])
    a = window(d,paid,changed,gain,possible)
    for k,data in a.items():
        close(v[k],data)
    mixed = a['window'].mean(1)
    lag = .5*(a['delay'][:,0]+a['delay'][:,3])
    for j,key in enumerate(MODES):
        row = s['policy'][key]
        close(row['J'],J[:,:,j].mean(0))
        eq(row['spent'],paid[...,j].sum((0,2)))
        eq(row['changed'],changed[...,j].sum((0,2)))
        close(row['mixed_J'],mixed[:,j].mean())
        close(row['mean_delay'],lag[:,j].mean())
        terminal = row['terminal']
        for k in ('no_waste','eligible','attempt','helpful','joint'):
            assert terminal[k]==v[k][:,j].sum()
        assert terminal['no_stock']==(v['available'][:,j]==0).sum()
        close(terminal['false_fee'],.0006*final[:,j].sum()+.00025*changed[:,3,-1,j].sum())
        for k,w in enumerate(EVENT):
            event(a,k,j,row['events'][WORLDS[w]])
    delta = J[:,0,1]-J[:,0,0]
    raw = s['difference_h22']
    close(raw['mean'],delta.mean())
    if np.ptp(delta):
        test = ttest_1samp(delta,0.)
        close([raw[k] for k in ('low','high','p')],[*test.confidence_interval(),test.pvalue])
    primary = {'keep_h22':delta+.0006*16/48}
    for j in (1,2,3):
        primary['joint_'+MODES[j]] = joint[:,0].astype(int)-joint[:,j].astype(int)
    controls = {'J_'+MODES[j]:mixed[:,j]-mixed[:,0] for j in (1,2,3,4,6)}
    for j in (3,4):
        controls['delay_'+MODES[j]] = lag[:,j]-lag[:,0]
    ok = check_family(s['main'],primary)
    extra = check_family(s['controls'],controls)
    assert s['primary']==ok and s['practical']==(ok and extra)


def verify(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['modes']==MODES and summary['worlds']==WORLDS and summary['events']==EVENT
    close(summary['margin'],.0002)
    with np.load(out/'paired.npz',allow_pickle=False) as archive:
        for name,base in [('test',231101),('confirm',231201)]:
            v = {k[len(name)+1:]:archive[k] for k in archive if k.startswith(name+'_')}
            f = root/(name+'.npz')
            assert sha256(f.read_bytes()).hexdigest()==summary['inputs'][f.name]
            eq(v['seeds'],[(s,j) for s in range(base,base+4) for j in range(32)])
            with np.load(f,allow_pickle=False) as d:
                check(dict(d),v,summary[name])
            print(name,'737280 decisions, states, costs, terminal pair, 6144 windows and 11 paired tests OK')
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit23.py LIFE_RESULTS ROUTE_RESULTS')
    verify(*map(Path,sys.argv[1:]))
