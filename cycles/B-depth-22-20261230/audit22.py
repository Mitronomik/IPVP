"""Audit B-depth-22 from the frozen files. No imports from the simulator."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = ('full','nogrow','norollback','immediate','threshold','challenge','blocked')
eq = np.testing.assert_array_equal


def close(x,y):
    np.testing.assert_allclose(x,y,atol=2e-13,rtol=1e-10)


def read(path):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def panel(path,base):
    pieces = [read(path/f'{s}.npz') for s in range(base,base+4)]
    d = {k:np.concatenate([v[k] for v in pieces]) for k in pieces[0]}
    eq(d['seeds'],[(s,i) for s in range(base,base+4) for i in range(32)])
    return d


def digest(row):
    return np.frombuffer(sha256(row.astype('<f8').tobytes()).digest(),dtype='u1')


def hashes(rows):
    return np.apply_along_axis(digest,-1,rows)


def weighted(x):
    return x[...,0]*.8+x[...,1]*.2


def common(d):
    a = d['action']
    assert a.shape[0]==128 and a.shape[2]==6 and a.shape[3] in (1,7)
    assert np.isin(a,np.arange(4)).all()
    n,w,ticks,m = a.shape
    shape = n,w,m
    width = np.broadcast_to((3+3*(d['seeds'][:,1]%2))[:,None,None],shape)
    snap_width = np.zeros(shape,int)
    stamp = np.full(shape,-1,int)
    old_stamp = stamp.copy()
    parent = np.broadcast_to(hashes(d['start'])[:,None,None],shape+(32,))
    backup = np.zeros_like(parent)
    for t in range(ticks):
        chosen = a[:,:,t]
        current = d['width'][:,:,t]
        valid = d['valid'][:,:,t]
        eq(d['archive'][:,:,t],stamp)
        eq(d['previous'][:,:,t],old_stamp)
        eq(current[...,0],width)
        eq(current[...,1],width)
        eq(current[...,2],np.where(width<9,width+3,0))
        eq(current[...,3],snap_width)
        eq(valid,current!=0)
        eq(np.take_along_axis(valid,chosen[...,None],axis=-1),True)
        states = d['weights'][:,:,t]
        eq(np.isfinite(states).all(-1),valid[...,0,:])
        eq(hashes(states[:,:,0]),parent[:,:,0])
        present = valid[...,0,3]
        eq(hashes(states[:,:,3])[present],backup[:,:,0][present])
        offered = np.take_along_axis(states,chosen[...,:1,None],axis=-2)[...,0,:]
        after = d['after'][:,:,t]
        eq(hashes(offered),after[:,:,0])
        eq(after[chosen==0],parent[chosen==0])
        eq(after[chosen==3],backup[chosen==3])
        active = chosen!=0
        backup = np.where(active[...,None],parent,backup)
        parent = after
        snap_width = np.where(active,width,snap_width)
        width = np.take_along_axis(current,chosen[...,None],axis=-1)[...,0]
        stamp,old_stamp = (np.where(chosen==3,old_stamp,np.where(active,t,stamp)),
                           np.where(active,stamp,old_stamp))
        truth = d['truth'][:,:,t]
        horizon = min(3,6-t)
        eq(np.isfinite(truth[...,:horizon,:]).all((-1,-2)),valid[...,0,:])
        assert np.isnan(truth[...,horizon:,:]).all()
        eq(np.take_along_axis(truth[...,0,:],chosen[...,:1,None],axis=-2)[...,0,:],
           d['test_loss'][:,:,t,0])
    size = d['width'][...,1:3]
    fees = 1200*size*(size+6)
    count = np.where(fees==0,0,810000//np.maximum(fees,1))
    eq(d['updates'],count)
    eq(d['mac'],count*fees)
    assert (d['mac']<=810000).all()
    eq(np.isfinite(d['small']).all(-1),d['valid'])
    assert np.isfinite(d['test_loss']).all()
    x = d['features']
    close(x[...,:2],d['small']-d['small'][...,:1,:])
    close(x[...,2],d['width']/9)
    close(x[...,0,8:12],d['prior'])
    assert x.shape[-1]==19
    eq(x[...,0,13],d['archive']>=0)
    eq(x[...,0,14],d['previous']>=0)
    for i in range(1,4):
        eq(x[...,i,6:],x[...,0,6:])


def replay_fit(d,w):
    x = d['features'][...,0,:,:]
    y = weighted(d['truth'])
    v = d['valid'][...,0,:].copy()
    v[...,0] = False
    f = x[v]
    delta = (y[...,:1,:]-y)[v]
    for j in range(3):
        prefix = str(j)+'_'
        close(w[prefix+'center'],f.mean(0))
        close(w[prefix+'scale'],np.maximum(f.std(0),1e-8))
        r = np.random.default_rng(222001+j)
        hidden = r.normal(0,1/np.sqrt(19),(19,48))
        eq(w[prefix+'hidden'],hidden)
        z = ((f-f.mean(0))/w[prefix+'scale']).clip(-6,6)
        phi = np.c_[np.ones(len(z)),z,np.tanh(z@hidden)]
        for h in range(3):
            valid = np.isfinite(delta[:,h])
            x1,y1 = phi[valid],delta[valid,h]
            coef = w[prefix+'head'][:,h]
            np.testing.assert_allclose(x1.T@(x1@coef-y1)+2*coef,0.,atol=1.e-10,rtol=0.)
    sm = weighted(d['small'][...,0,:,:])
    totals = []
    for fee in w['grid']:
        a = np.nanargmin(sm+fee*(np.arange(4)!=0),axis=-1)
        totals.append((np.take_along_axis(y[...,0],a[...,None],axis=-1)[...,0]+.00025*(a>0)).mean())
    close(w['costs'],totals)
    eq(w['threshold'],w['grid'][np.argmin(totals)])


def replay_actions(d,w):
    x = d['features']
    est = []
    for j in range(3):
        prefix = str(j)+'_'
        z = ((x-w[prefix+'center'])/w[prefix+'scale']).clip(-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
        est.append(phi@w[prefix+'head'])
    pred = np.mean(est,axis=0)
    pred[...,0,:] = 0.
    close(pred,d['pred'])
    for j,mode in enumerate(MODES):
        for t in range(6):
            valid = d['valid'][:,:,t,j].copy()
            if mode=='nogrow':
                valid[...,2] = False
            if mode in ('blocked','norollback'):
                valid[...,3] = False
            if mode=='threshold':
                score = -weighted(d['small'][:,:,t,j])-w['threshold']*(np.arange(4)>0)
            else:
                h = 1 if mode=='immediate' else min(6-t,3)
                score = pred[:,:,t,j,:,:h].sum(-1)-.00025*(np.arange(4)>0)
            action = np.where(valid,score,-np.inf).argmax(-1)
            if j>=5 and t<3:
                action[:] = 1 if t<2 else 2
            eq(action,d['action'][:,:,t,j])
    for key in ('after','features','valid','small','action','law','motor','pred','archive','previous','code'):
        eq(d[key][:,0,:3],d[key][:,1,:3])
        eq(d[key][:,1,:5],d[key][:,2,:5])
    eq(d['after'][:,:,:3,5],d['after'][:,:,:3,6])
    eq(d['action'][:,:,2,5:],2)


def metrics(d,r):
    a = d['action']
    costs = weighted(d['test_loss'])+.00025*(a>0)
    actual = weighted(d['truth'])
    diffs = {}
    local = weighted(d['small'][...,0,:,:])
    for h in (1,2):
        effect = actual[...,:1,h]-actual[...,1:,h]
        guesses = {'learned':d['pred'][...,0,1:,h], 'zero':0., 'direct':local[...,:1]-local[...,1:]}
        losses = {}
        for k,estimate in guesses.items():
            err = (estimate-effect)**2
            losses[k] = np.array([row[np.isfinite(row)].mean() for row in err])
            close(np.sqrt(losses[k].mean()),r['rmse'][str(h)][k])
        for k in ('zero','direct'):
            diffs[k+str(h)] = losses[k]-losses['learned']
    for i,mode in enumerate(MODES):
        choices = a[...,i]
        eq(np.bincount(choices.ravel(),minlength=4),r['counts'][mode])
        close(costs[...,i].mean(),r['J'][mode])
        close(d['test_loss'][...,i,1].mean(),r['old'][mode])
        mac = d['mac'][...,i,:]
        eq(mac.sum(),r['train_mac'][mode])
        billed = mac[...,0][choices==1].sum()+mac[...,1][choices==2].sum()
        eq(mac.sum()-billed,r['discarded_mac'][mode])
        if 1<=i<=4:
            diffs[mode] = costs[...,i].mean((1,2))-costs[...,0].mean((1,2))
    p = {}
    votes = {}
    assert len(diffs)==8 and diffs.keys()==r['tests'].keys()
    for k,row in diffs.items():
        rec = r['tests'][k]
        ci = (0.,0.)
        p[k] = 1.
        if np.any(row):
            result = ttest_1samp(row,0)
            p[k] = result.pvalue
            ci = result.confidence_interval()
        series = np.array([y.mean() for y in np.split(row,4)])
        close(series,rec['series'])
        close([row.mean(),*ci],[rec[x] for x in ('mean','low','high')])
        np.testing.assert_allclose(p[k],rec['p'],rtol=1e-8,atol=0.)
        eq((row>0).sum(),rec['positive'])
        votes[k] = ci[0]>0 and (series>0).sum()>=3
    holm = 0.
    for j,k in enumerate(sorted(p,key=p.get)):
        holm = min(1.,max(holm,p[k]*(8-j)))
        np.testing.assert_allclose(holm,r['tests'][k]['holm'],rtol=1e-8,atol=0.)
        votes[k] = bool(votes[k] and holm<=.05)
        assert votes[k]==r['tests'][k]['passed']
    g,p = a[...,0]==2,a[...,0]==3
    optimal = np.nanargmin(actual[...,0]+.00025*(np.arange(4)>0),axis=-1)==2
    effect = actual[...,1,0]-actual[...,2,0]
    eq([g.sum(),(effect[g]>0).sum(),(effect[g]<0).sum(),optimal.sum(),optimal[~g].sum()],
       [r['growth'][k] for k in ('chosen','helped','hurt','optimal','missed')])
    effect = actual[...,0,0]-actual[...,3,0]-.00025
    sustained = 0
    for i,w,t in zip(*np.where(p[...,:4])):
        rejected = digest(d['weights'][i,w,t,0])
        sustained += not any(np.array_equal(rejected,d['after'][i,w,j,0]) for j in (t+1,t+2))
    eq([p.sum(),(effect[p]>0).sum(),(effect[p]<0).sum(),p[...,:4].sum(),sustained],
       [r['rollback'][k] for k in ('chosen','helped','hurt','eligible','sustained')])
    rec = r['challenge']
    restored = np.all(d['after'][:,:,3:,5]==d['after'][:,:,1,None,5],axis=-1)
    eq(rec['access'],(a[:,:,3:,5]==3).any(-1).sum(0))
    eq(rec['ever'],restored.any(-1).sum(0))
    eq(rec['all_three'],restored.all(-1).sum(0))
    eq(rec['last'],restored[:,:,-1].sum(0))
    diff = costs[:,:,3:,6]-costs[:,:,3:,5]
    close(diff.mean((0,2)),[rec[k] for k in ('first_return','persistent','last_return')])
    close(diff.mean(),rec['mean'])
    cover = {'growth':g.reshape(128,-1).any(1).sum(),'rollback':p.reshape(128,-1).any(1).sum()}
    safe = d['test_loss'][...,0,1].mean()-d['test_loss'][...,1,1].mean()<=.002
    assert safe==r['safe'] and cover==r['coverage']
    assert all(votes[k] for k in votes if k not in MODES)==r['primary']
    practical = bool(all(votes.values()) and min(cover.values())>=12 and safe)
    assert practical==r['practical']
    return practical


def main(p):
    report = json.loads((p/'summary.json').read_text())
    w = read(p/'models.npz')
    eq(w['grid'],[0.,.00025,.001,.0025,.005,.01,.02])
    eq(report['actions'],list('KFGP'))
    eq(report['modes'],MODES)
    eq(report['seeds'],[222001,222002,222003])
    eq(report['worlds'],[[0,0,1,0,0,0],[0,0,1,1,1,1],[0,0,1,1,1,0]])
    eq([report['training_quota'],report['other_reserve']],[1620000,600000])
    train = panel(p,223001)
    common(train)
    replay_fit(train,w)
    print('Training: 128 lines, 3 random projections and 9 ridge normal equations verified.')
    print('Minimum training cost threshold:',float(w['threshold']))
    outcomes = []
    for name,base in [('test',223101),('confirm',223201)]:
        d = panel(p,base)
        common(d)
        replay_actions(d,w)
        outcomes.append(metrics(d,report[name]))
        print(name,d['action'].size,'decisions, matching prefix states, forecasts, 8 tests and Holm verdicts.')
    assert all(outcomes)==report['passed']
    print('End-to-end criterion:',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit22.py RESULTS')
    main(Path(sys.argv[1]))
