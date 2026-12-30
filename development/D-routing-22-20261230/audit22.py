"""Check D-routing-22 independently using primary trajectories."""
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



MODES = ['full','short','medium','legacy','paced','clock','reverse','threshold','hold','seed1','seed2','seed3']


def reconstruct(d):
    # Positions of the latest accepted proposals on each observed prefix.
    routes = d['route']
    assert routes.shape==(128,4,48,12) and np.isin(routes,range(5)).all()
    assert (routes[:,:,0]!=1).all()
    eq(routes[:,2],routes[:,3])
    for key in ('alarm','sigma','cue'):
        eq(d[key][:,2],d[key][:,3])
    for key in ('alarm','sigma','cue','loss','cause','proposal','route','action','J'):
        eq(d[key][:,1,:47],d[key][:,2,:47])
        eq(d[key][:,1,:47],d[key][:,3,:47])
    for k in (1,3):
        eq(np.ptp(d['loss'][:,k],axis=-1),0.)
        eq(d['cause'][:,k],-1)
        eq(d['proposal'][:,k,:,2:],-1)
    eq(d['cause'][:,2,47],2)
    paid = routes>=2
    assert (paid.sum(2)<=16).all()
    for start in range(0,48,3):
        assert (paid[:,:,:start+3,4].sum(2)<=start//3+1).all()
    for j in (5,6):
        eq(np.where(paid[...,j])[2],np.tile(np.arange(0,48,3),512))
    eq(routes[:,:,::3,6],3)
    eq(routes[...,8],0)
    i,w,t,k = np.indices(routes.shape)
    picked = d['proposal'][i,w,t,routes]
    loc = np.maximum.accumulate(np.where(picked>0,t+1,0),axis=2)
    active = np.insert(picked,0,0,axis=2)[i,w,loc,k]
    eq(active,d['action'])
    previous = np.concatenate((active[:,:,:1]*0,active[:,:,:-1]),axis=2)
    changed = active!=previous
    physical = d['loss'][i,w,t,active]
    charges = np.stack((physical,.0006*paid,.00025*changed),axis=-1)
    bills = charges.sum(-1)
    np.testing.assert_allclose(d['J'],bills,rtol=0.,atol=2.e-15)
    return previous,charges,paid


def optimum(d,v,previous,paid,summary):
    # Enumerate (stock, route, old action) in one tensor. Use a last action index
    # instead of reducing over one route at a time as in the original script.
    shape = 512,17,9
    nxt = np.zeros(shape)
    r = np.arange(512)
    stock = np.arange(17)[:,None]
    charge = (np.arange(5)>=2).astype(int)
    left = stock-charge
    old = np.arange(9)
    before = 16-np.concatenate([paid[:,:,:1]*0,paid[:,:,:-1]],axis=2).cumsum(2)
    eq(before,v['remaining'])
    for t in reversed(range(48)):
        prop = d['proposal'][:,:,t].reshape(512,5,1)
        action = np.where(prop==-1,old,prop)
        incurred = (d['loss'][:,:,t].reshape(512,9)[r[:,None,None],action]+.0006*charge[:,None]
                    +.00025*(action!=old))
        if not t:
            incurred[:,1] = np.inf
        plan = nxt[r[:,None,None,None],left[None,:,:,None],action[:,None]]+incurred[:,None]
        plan[:,0,2:] = np.inf
        nxt = plan.min(axis=2)
        assert np.isfinite(nxt).all()
        a = previous[:,:,t].ravel()
        q = d['route'][:,:,t,0].ravel()
        b = before[:,:,t].ravel()
        chosen = plan[r,b,q,a]
        best = nxt[r,b,a]
        free = np.minimum(plan[r,b,0,a],plan[r,b,1,a])
        free_now = np.minimum(incurred[r,0,a],incurred[r,1,a])
        close(v['dp_gap'][:,:,t].ravel(),chosen-best)
        close(v['immediate'][:,:,t].ravel(),free_now-incurred[r,q,a])
        close(v['extended'][:,:,t].ravel(),free-chosen)
        close(v['last_token'][:,:,t].ravel(),np.where(b>0,nxt[r,b-1,a]-best,0.))
    lower = nxt[:,-1,0].reshape(128,4)/48
    close(v['lower'],lower)
    assert (v['J']>=lower[...,None]-1.e-13).all()
    close(v['dp_gap'].sum(2),48*(v['J'][...,0]-lower))
    s = summary['dp']
    close(s['J'],lower.mean(0))
    i,f = (v[k][:,0][paid[:,0]]>0. for k in ('immediate','extended'))
    for k,m in [('now',i),('future',f),('delayed',~i&f),('reversed',i&~f)]:
        assert s[k]==m.sum()
    assert s['total']==paid[:,0].sum()
    for k,key in [('loss','dp_gap'),('margin','last_token')]:
        close(s[k],[x.mean() for x in np.split(v[key][:,0],2,axis=1)])


def terminal(d,v,previous,paid,summary):
    final = d['route'][:,2,-1,:]
    free = np.empty_like(final,dtype=float)
    selected,minimum = np.empty_like(free),np.empty_like(free)
    for i,k in np.ndindex(final.shape):
        a = previous[i,2,-1,k]
        costs = []
        for j,x in enumerate(d['proposal'][i,2,-1]):
            action = x if x>0 else a
            costs.append(d['loss'][i,2,-1,action]+(.0006*(j>=2)+.00025*(action!=a)))
        free[i,k],minimum[i,k],selected[i,k] = min(costs[:2]),min(costs[2:]),costs[final[i,k]]
    close(selected,d['J'][:,2,-1])
    close(free-selected,v['free_gain'])
    eq(~paid[:,1].any(1),v['no_waste'])
    eq(final>=2,v['attempt'])
    eq((selected<free)&(final>=2),v['helpful'])
    eq(minimum<free,v['eligible'])
    eq(v['helpful']&v['no_waste'],v['joint'])
    match = np.logical_and.reduce([v['eligible'][:,k] for k in [0,3,7]])
    eq(match,v['common'])
    assert summary['common']==match.sum()
    for k,label in enumerate(MODES):
        x = summary['terminal'][label]
        for field in ('no_waste','attempt','helpful','eligible','joint'):
            assert x[field]==v[field][:,k].sum()
        assert x['joint_common']==v['joint'][match,k].sum()
        assert x['no_stock']==(paid[:,2,:-1,k].sum(1)==16).sum()
        assert x['final_waste']==paid[:,1,-1,k].sum()
        close(x['J_end'],d['J'][:,1:,-1,k].mean(0))



def usage(q,y):
    moments = [np.flatnonzero(row>=2) for row in q]
    assert y['n']==sum(map(len,moments))
    assert y['first_half']==sum((row<24).sum() for row in moments)
    assert y['untouched']==sum(len(row)==0 for row in moments)
    assert y['spent']==sum(len(row)==16 for row in moments)
    ends = [row[-1] if len(row)==16 else 48 for row in moments]
    assert y['early']==sum(t<24 for t in ends)
    assert y['median_final_or_T']==np.median(ends)
    intervals = np.concatenate([np.diff(row) for row in moments])
    close(y['mean_interval'],intervals.mean() if len(intervals) else None)
    close(y['remaining_half'],16-y['first_half']/len(moments))
    close(y['mean_first_or_T'],np.mean([row[0] if len(row) else 48 for row in moments]))
    eq(y['distribution'],[(q==j).sum() for j in range(5)])


def check(d,v,s):
    eq(d['modes'],MODES)
    eq(d['seeds'],v['seeds'])
    previous,charges,paid = reconstruct(d)
    terminal(d,v,previous,paid,s)
    optimum(d,v,previous[...,0],paid[...,0],s)
    close(v['parts'],charges[:,0].mean(1))
    J = d['J'].mean(2)
    late = d['J'][:,0,24:].mean(1)
    close(J,v['J'])
    close(late,v['late'])
    for k,label in enumerate(MODES):
        x = s['policy'][label]
        close(x['J'],J[:,0,k].mean())
        close(x['late'],late[:,k].mean())
        close(x['parts'],charges[:,0,:,k].mean((0,1)))
        assert x['changes']==(charges[:,0,:,k,2]>0).sum()
        close(x['J_by_series'],[a.mean() for a in np.split(J[:,0,k],4)])
        usage(d['route'][:,0,:,k],s['timing'][label])
    gain = J[:,0,1:9]-J[:,0,0,None]
    close(gain,v['gain'])
    primary = check_family(s['main'],dict(zip(MODES[1:9],gain.T,strict=True)))
    y = v['joint'].astype(float)
    secondary = check_family(s['controls'],{
        'joint_threshold':y[:,0]-y[:,7],
        'joint_legacy':y[:,0]-y[:,3],
        'late_legacy':late[:,3]-late[:,0]})
    assert s['primary']==primary and s['practical']==(primary and secondary)
    same = d['route'][:,0,:,0]==d['route'][:,0,:,7]
    assert s['same_route_threshold']==same.sum() and s['same_line_threshold']==same.all(1).sum()


def verify(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['modes']==MODES
    with np.load(out/'paired.npz',allow_pickle=False) as archive:
        for name,base in [('test',221101),('confirm',221201)]:
            v = {k[len(name)+1:]:archive[k] for k in archive if k.startswith(name+'_')}
            f = root/(name+'.npz')
            assert sha256(f.read_bytes()).hexdigest()==summary['inputs'][f.name]
            eq(v['seeds'],[(s,j) for s in range(base,base+4) for j in range(32)])
            with np.load(f,allow_pickle=False) as d:
                check(dict(d),v,summary[name])
            print(name,'294912 decisions, charges and states, terminal pair, hindsight values, 11 paired tests OK')
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit22.py LIFE_RESULTS ROUTE_RESULTS')
    verify(*map(Path,sys.argv[1:]))
