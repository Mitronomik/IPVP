"""Audit B-depth-23 from the frozen files. No imports from the simulator."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = ('full','frozen','nogrow','norollback','K','F','threshold','challenge','blocked')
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
    assert a.shape[0]==128 and a.shape[2]==6 and a.shape[3] in (1,9)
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
        backup = np.where((chosen==2)[...,None],parent,backup)
        parent = after
        snap_width = np.where(chosen==3,0,np.where(chosen==2,width,snap_width))
        width = np.take_along_axis(current,chosen[...,None],axis=-1)[...,0]
        stamp,old_stamp = (np.where(chosen==0,stamp,np.where(chosen==3,old_stamp,t)),
                           np.where(chosen==3,-1,np.where(chosen==2,stamp,old_stamp)))
        truth = d['truth'][:,:,t]
        horizon = min(3,6-t)
        eq(np.isfinite(truth[...,:horizon,:]).all((-1,-2)),valid[...,0,:])
        assert np.isnan(truth[...,horizon:,:]).all()
        fixed = d['fixed'][:,:,t]
        eq(np.isfinite(truth),np.isfinite(fixed))
        eq(truth[...,0,:],fixed[...,0,:])
        for h in (1,2):
            sizes = current[...,0,:]
            prices = 1200*sizes*(sizes+6)
            charged = np.where((prices>0)&(h<horizon),810000//np.maximum(prices,1)*prices,0)
            eq(d['follow_mac'][:,:,t,:,h-1],charged)
            eq(d['follow_hash'][:,:,t,:,h-1].any(-1),charged>0)
        if m>1:
            alts = d['trial'][:,:,t]
            eq(np.isfinite(alts).all(-1),valid[...,7,:])
            eq(np.take_along_axis(alts,chosen[...,7:8,None],axis=-2)[...,0,:],d['test_loss'][:,:,t,7])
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
    eq(x[...,0,14],d['valid'][...,3])
    for i in range(1,4):
        eq(x[...,i,6:],x[...,0,6:])


def replay_fit(d,w,key):
    x = d['features'][...,0,:,:]
    y = weighted(d[key])
    v = d['valid'][...,0,:].copy()
    v[...,0] = False
    f = x[v]
    delta = (y[...,:1,:]-y)[v]
    for j in range(3):
        prefix = str(int(key=='fixed'))+'_'+str(j)+'_'
        close(w[prefix+'center'],f.mean(0))
        close(w[prefix+'scale'],np.maximum(f.std(0),1e-8))
        r = np.random.default_rng(232001+j)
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
    for bank in range(2):
        est = []
        for j in range(3):
            prefix = f'{bank}_{j}_'
            z = ((x-w[prefix+'center'])/w[prefix+'scale']).clip(-6,6)
            phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
            est.append(phi@w[prefix+'head'])
        pred = np.mean(est,axis=0)
        pred[...,0,:] = 0.
        close(pred,d['pred'][...,bank,:,:])
    eq(d['pred'][...,0,:,0],d['pred'][...,1,:,0])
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
                h = min(6-t,3)
                score = d['pred'][:,:,t,j,int(j==1),:,:h].sum(-1)-.00025*(np.arange(4)>0)
            action = np.where(valid,score,-np.inf).argmax(-1)
            if j>=7 and t<3:
                action[:] = 1 if t<2 else 2
            if mode in ('K','F'):
                action[:] = int(mode=='F')
            eq(action,d['action'][:,:,t,j])
    for key in ('after','features','valid','small','action','law','motor','pred','archive','previous','code','trial','test_loss'):
        eq(d[key][:,0,:3],d[key][:,1,:3])
        eq(d[key][:,1,:5],d[key][:,2,:5])
    eq(d['after'][:,:,:3,7],d['after'][:,:,:3,8])
    eq(d['action'][:,:,2,7:],2)


def budgets(d,r,names):
    eq(d['follow_mac'].sum(),r['continuation_mac'])
    for i,mode in enumerate(names):
        a = d['action'][...,i]
        mac = d['mac'][...,i,:]
        eq(mac.sum(),r['train_mac'][mode])
        billed = mac[...,0][a==1].sum()+mac[...,1][a==2].sum()
        eq(mac.sum()-billed,r['discarded_mac'][mode])

def family(diffs,report):
    assert set(diffs)==set(report) and len(diffs)==9
    p,votes = {},{}
    for k,row in diffs.items():
        rec = report[k]
        values = row[np.isfinite(row)]
        series = [np.nanmean(x) if np.isfinite(x).any() else None for x in np.split(row,4)]
        enough = len(values)>=24 and None not in series
        assert enough==rec['eligible'] and rec['n']==len(values)
        for actual,stored in zip(series,rec['series']):
            if actual is None:
                assert stored is None
            else:
                close(actual,stored)
        eq((values>0).sum(),rec['positive'])
        p[k],votes[k] = 1.,False
        if len(values):
            close(values.mean(),rec['mean'])
        else:
            assert rec['mean'] is None
        if len(values)>1:
            if np.ptp(values):
                test = ttest_1samp(values,0.)
                ci,prob = test.confidence_interval(),test.pvalue
            else:
                ci,prob = (values[0],values[0]),float(values[0]==0)
            close(ci,[rec['low'],rec['high']])
            if enough:
                p[k],votes[k] = prob,ci[0]>0 and sum(x>0 for x in series)>=3
        np.testing.assert_allclose(p[k],rec['p'],rtol=1.e-7,atol=0.)
    floor = 0.
    for j,k in enumerate(sorted(p,key=p.get)):
        floor = min(1.,max(floor,p[k]*(9-j)))
        np.testing.assert_allclose(floor,report[k]['holm'],rtol=1.e-7,atol=0.)
        votes[k] = bool(votes[k] and floor<=.05)
        assert votes[k]==report[k]['passed']
    return votes


def metrics(d,r):
    a = d['action']
    costs = weighted(d['test_loss'])+.00025*(a>0)
    budgets(d,r,MODES)
    diffs = {}
    for i,mode in enumerate(MODES):
        eq(np.bincount(a[...,i].ravel(),minlength=4),r['counts'][mode])
        close(costs[...,i].mean(),r['J'][mode])
        close(d['test_loss'][...,i,1].mean(),r['old'][mode])
        if i in range(1,7):
            diffs[mode] = costs[...,i].mean((1,2))-costs[...,0].mean((1,2))
    truth = weighted(d['truth'])
    delta = (truth[:,:,:4,:1]-truth[:,:,:4,1:]).sum(-1)
    losses = {}
    for j,key in enumerate(('full','fixed','zero')):
        guess = d['pred'][:,:,:4,0,j,1:].sum(-1) if j<2 else 0.
        err = (delta-guess)**2
        losses[key] = (np.nansum(err,axis=-1)/np.isfinite(err).sum(-1)).mean((1,2))
        close(np.sqrt(losses[key].mean()),r['rmse'][key])
        if j:
            diffs['vs_'+key] = losses[key]-losses['full']
    damage = weighted(d['trial'][:,0,2,2])-weighted(d['trial'][:,0,2,1])>.00025
    effects = costs[:,:,3:,8].mean(-1)-costs[:,:,3:,7].mean(-1)
    diffs['damage'] = np.where(damage,effects.mean(1),np.nan)
    votes = family(diffs,r['tests'])
    again = a[:,:,3:,7]
    parent = d['after'][:,:,1,7]
    initial = np.all(d['after'][:,:,3,7]==parent,axis=-1)
    eq(initial,again[:,:,0]==3)
    stable = initial&np.all(again[:,:,1:]!=2,axis=-1)
    alt = weighted(d['trial'][:,:,3])+.00025*(np.arange(4)>0)
    beats = alt[...,3]<alt[...,0]
    best = np.nanargmin(alt,axis=-1)==3
    for name,ix in [('harm',damage),('other',~damage)]:
        row = r['challenge'][name]
        eq(ix.sum(),row['n'])
        for key,data in [('first',initial),('sustained',stable),('beats_keep',beats),('best',best),
                         ('hits',initial&best),('later',(again[:,:,1:]==3).any(2)),('access',(again==3).any(2))]:
            eq(data[ix].sum(0),row[key])
        if ix.any():
            close(effects[ix].mean(0),row['benefit'])
    g,p = a[...,0]==2,a[...,0]==3
    local = truth[...,0]+.00025*(np.arange(4)>0)
    opt = np.nanargmin(local,axis=-1)
    for k,selected,action,reference,contrast in [('growth',g,2,1,'beats_F'),('rollback',p,3,0,'beats_K')]:
        eq([selected.sum(),(opt[selected]==action).sum(),(opt[~selected]==action).sum(),
            (local[...,action][selected]<local[...,reference][selected]).sum()],
           [r[k][q] for q in ('chosen','best','missed',contrast)])
    eq(d['valid'][...,0,3].sum(),r['rollback']['available'])
    cover = dict(growth=g.any((1,2)).sum(),rollback=p.any((1,2)).sum(),sustained=stable[damage].any(1).sum())
    safe = d['test_loss'][...,0,1].mean()-d['test_loss'][...,2,1].mean()<=.002
    assert safe==r['safe'] and cover==r['coverage']
    assert all(votes[k] for k in ('vs_fixed','vs_zero','frozen'))==r['primary']
    practical = bool(all(votes.values()) and min(cover.values())>=12 and safe)
    assert practical==r['practical']
    return practical


def main(p):
    report = json.loads((p/'summary.json').read_text())
    w = read(p/'models.npz')
    eq(w['grid'],[0.,.00025,.001,.0025,.005,.01,.02])
    eq(report['actions'],list('KFGP'))
    eq(report['modes'],MODES)
    eq(report['seeds'],[232001,232002,232003])
    eq(report['worlds'],[[0,0,1,0,0,0],[0,0,1,1,1,1],[0,0,1,1,1,0]])
    eq([report['training_quota'],report['other_reserve']],[1620000,600000])
    train = panel(p,233001)
    common(train)
    budgets(train,report['train'],('explore',))
    forced = (train['seeds'][:,1]//4)%2==0
    eq(train['action'][forced,0,:3,0],np.tile([1,1,2],(64,1)))
    for key in ('truth','fixed'):
        replay_fit(train,w,key)
    print('Training: 128 lines, 2 targets, 3 random projections and 18 ridge normal equations verified.')
    print('Minimum training cost threshold:',float(w['threshold']))
    outcomes = []
    for name,base in [('test',233101),('confirm',233201)]:
        d = panel(p,base)
        common(d)
        replay_actions(d,w)
        outcomes.append(metrics(d,report[name]))
        print(name,d['action'].size,'decisions, matching prefix states, forecasts, 9 tests and Holm verdicts.')
    assert all(outcomes)==report['passed']
    print('End-to-end criterion:',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit23.py RESULTS')
    main(Path(sys.argv[1]))
