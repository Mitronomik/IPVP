"""Independent replay of D-routing-21 statistics and trajectory summaries."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import ttest_1samp


def close(a,b):
    if b is None:
        assert a is None
    else:
        np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)


def check_family(table,lines,labels):
    flags = []
    pvals = {}
    for key,x in zip(labels,lines.T,strict=True):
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
        ok = adjusted<=.05 and row['low']>0 and sum(x>0 for x in row['series'])>=3
        assert ok==row['passed']
        flags.append(ok)
    return all(flags)


def counted(mask):
    return {'events':int(mask.sum()),'lines':int(np.count_nonzero(mask.reshape(len(mask),-1).any(1)))}

POLICIES = ['full','always','never','hold','self','reverse','quiet','random','clock',
            'shuffle','type_self','type_reverse','type_quiet']
LABELS = ['keep','read','self','reverse','quiet']
eq = np.testing.assert_array_equal


def trace(world,route):
    # For every step use the most recent nonnegative proposal. Candidates in later
    # steps cannot enter an earlier prefix maximum.
    i,w,t = np.indices(route.shape)
    proposals = world['proposal'][i,w,t,route]
    pos = np.maximum.accumulate(np.where(proposals>=0,t+1,0),axis=-1)
    acted = np.insert(proposals,0,0,axis=2)[i,w,pos]
    prev = np.roll(acted,1,axis=-1)
    prev[...,0] = 0
    mse = world['loss'][i,t,acted]
    return acted,prev,mse,.0006*(route>=2),.00025*(acted!=prev)


def local(d,v):
    q = d['route'][...,0]
    eq(q,v['route'])
    active,prev,*_ = trace(d,q)
    before = np.zeros_like(q)
    before[...,1:] = np.cumsum(q>=2,axis=-1)[...,:-1]
    eq(before<16,v['available'])
    for k in range(5):
        eq((q==k).sum(-1),v['freq'][...,k])
    assert (v['freq'].sum(-1)==48).all()
    # Enumerate feasible choices and projected effects from the state actually visited.
    for i,w,t in np.ndindex(q.shape):
        p = i,w,t
        options = [0]+([1] if t>0 else [])+([2,3,4] if before[p]<16 else [])
        assert q[p]==min(options,key=d['scores'][p].__getitem__)
        free = 1 if t and d['scores'][p][1]<d['scores'][p][0] else 0
        assert v['free'][p]==free
        actions = {j:(prev[p] if d['proposal'][p][j]==-1 else d['proposal'][p][j]) for j in options}
        costs = {j:d['loss'][i,t,act]+(.0006*(j>=2)+.00025*(act!=prev[p])) for j,act in actions.items()}
        best = min(costs,key=costs.get)
        actual = costs[q[p]]
        assert v['oracle'][p]==best
        assert abs(v['gain'][p]-(costs[free]-actual))<1.e-13
        assert abs(v['regret'][p]-(actual-costs[best]))<1.e-13
        assert v['changed'][p]==(active[p]!=actions[free])
        assert v['missed'][p]==(q[p]<2 and any(costs[j]<actual for j in options if j>=2))


def subgroups(d,v,s):
    q = v['route']
    i,w,t = np.indices(q.shape)
    paid = q>=2
    prev = np.zeros_like(q)
    prev[:,:,1:] = d['cause'][:,None,:-1]
    cause = d['cause'][i,t]
    available = v['available']
    pause = np.zeros_like(paid)
    for k in range(4,48):
        pause[:,:,k] = paid[:,:,:k-3].any(2)&~paid[:,:,k-3:k].any(2)&available[:,:,k]
    masks = {'all':i>=0,'high':(t>0)&d['high'],'low':(t>0)&~d['high'],
             'changed':(t>0)&(prev!=cause),'repeated':(t>0)&(prev==cause),'after_pause':pause}
    for k,key in enumerate(('self','motor','world')):
        masks[key] = cause==k
    for width in (3,6):
        masks['width'+str(width)] = d['width'][i]==width
    for u in np.unique(d['seeds'][:,0]):
        masks[str(u)] = d['seeds'][i,0]==u
    for k,key in enumerate(('HLH','HLL','HHH')):
        masks[key] = w==k
        masks[key+'_after_pause'] = (w==k)&pause
    assert set(masks)==set(s['groups'])
    for label,mask in masks.items():
        val = s['groups'][label]
        use = mask&paid
        assert val['route']==np.bincount(q[mask],minlength=5).tolist()
        ordinary = dict(n=mask,paid=use,optional_skip=mask&~paid&available,changed=use&v['changed'],
                        helped=use&(v['gain']>0),hurt=use&(v['gain']<0),tied=use&(v['gain']==0),
                        missed=mask&v['missed'],opportunities=mask&available)
        for k,m in ordinary.items():
            assert counted(m)==val[k]
        close(v['regret'][mask].mean() if mask.any() else None,val['regret'])
        close(v['gain'][use].mean() if use.any() else None,val['paid_gain'])
    for label,z in s['worlds'].items():
        k = masks[label].all(axis=2)
        n = v['freq'][k][:,2:]
        eq(z['no_purchases'],(n.sum(1)==0).sum())
        eq(z['one_type'],((n>0).sum(1)==1).sum())
        eq(z['all_spent'],(n.sum(1)==16).sum())
        eq(z['early'],(~available[k][:,-1]).sum())
        close(n.sum(1).mean(),z['mean_paid'])
    for j,key in enumerate(LABELS):
        mask = (q==j)&(available&(t>0) if j<2 else True)
        assert s['counts'][key]==counted(mask)
    diversity = ((v['freq'][...,2:]>0).sum(-1)>1)
    assert s['counts']['diverse']==counted(diversity)
    assert s['coverage']==all(item['lines']>=12 for item in s['counts'].values())


def check(d,v,s):
    eq(d['modes'],POLICIES)
    eq(d['seeds'],v['seeds'])
    routes = d['route']
    cost = d['J']
    assert (routes[:,:,:,1]==(np.arange(48)>0)).all()
    assert not (routes[...,2]==1).any()
    assert not routes[...,3].any()
    assert np.isin(routes,range(5)).all()
    assert not (routes[:,:,0,:]==1).any()
    paid = routes>=2
    full = routes[...,0]
    assert (paid.sum(2)<=16).all()
    eq(paid[...,7].sum(2),16)
    eq(np.sort(routes[...,9],axis=2),np.sort(full,axis=2))
    eq(routes[:,:,0,9],full[:,:,0])
    for j in (4,5,6,8):
        eq(np.where(paid[...,j])[2],np.tile(np.arange(0,48,3),128*3))
        if j!=8:
            eq(routes[:,:,::3,j],j-2)
    for j in range(3):
        q = routes[...,10+j]
        eq(q>=2,full>=2)
        eq(q[full>=2],j+2)
        frozen = np.where(full>=2,j+2,full)
        *_,m,b,u = trace(d,frozen)
        close(m+b+u,v['fixed'][...,j])
        close((m+b+u).mean(),s['fixed_free_choices'][j])
    for j,name in enumerate(POLICIES):
        a,_,m,p,f = trace(d,routes[...,j])
        eq(a,d['action'][...,j])
        close(m+p+f,cost[...,j])
        x = s['policy'][name]
        eq(x['updates'],(f>0).sum())
        eq(x['probes'],(p>0).sum())
        close(x['J'],cost[...,j].mean())
        close(x['mse'],m.mean())
        pieces = np.stack([z.reshape(128,-1).mean(1) for z in (m,p,f)],axis=1)
        if j==0:
            baseline = pieces
        else:
            close(pieces-baseline,v['contributions'][:,j-1])
            close((pieces-baseline).mean(0),s['breakdown'][name])
    lines = cost.reshape(128,-1,len(POLICIES)).mean(1)
    close(lines,v['line_J'])
    diffs = lines[:,1:]-lines[:,:1]
    close(diffs,v['gain_line'])
    ok = check_family(s['main'],diffs[:,:8],POLICIES[1:9])
    ctrl = check_family(s['controls'],diffs[:,8:],POLICIES[9:])
    local(d,v)
    subgroups(d,v,s)
    assert ok==s['primary'] and s['practical']==(ok and ctrl and s['coverage'])


def verify(root,out):
    summary = json.loads((out/'summary.json').read_text())
    assert summary['modes']==POLICIES and summary['routes']==LABELS
    assert summary['parts']==['mse','probe','change']
    with np.load(out/'paired.npz',allow_pickle=False) as archive:
        for name,base in [('test',211101),('confirm',211201)]:
            v = {k[len(name)+1:]:archive[k] for k in archive if k.startswith(name+'_')}
            f = root/(name+'.npz')
            assert sha256(f.read_bytes()).hexdigest()==summary['inputs'][f.name]
            eq(v['seeds'],[(s,j) for s in range(base,base+4) for j in range(32)])
            with np.load(f,allow_pickle=False) as d:
                check(dict(d),v,summary[name])
            print(name,'18432 routing decisions and local alternatives, 13 paths, 3 frozen free schedules, 12 paired tests OK')
    for key in ('primary','practical'):
        assert summary[key]==(summary['test'][key] and summary['confirm'][key])
    assert summary['passed']==summary['practical']


if __name__=='__main__':
    if len(sys.argv)!=3 or not __debug__:
        raise SystemExit('python3 -B audit21.py LIFE_RESULTS ROUTE_RESULTS')
    import replay21
    verify(*map(Path,sys.argv[1:]))
    replay21.verify(Path(sys.argv[1]))
