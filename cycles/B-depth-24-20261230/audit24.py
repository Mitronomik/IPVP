"""Audit B-depth-24 from the frozen files. No imports from the simulator."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = ('full','first','mean','last','short','nogrow','norollback','K','F','challenge','blocked')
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
    assert a.shape[0]==128 and a.shape[2]==6 and a.shape[3] in (1,11)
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
        eq(np.isfinite(truth).all((-1,-2)),valid[...,0,:])
        assert np.isnan(truth[~valid[...,0,:]]).all()
        horizon = 3
        for h in (1,2):
            sizes = current[...,0,:]
            prices = 1200*sizes*(sizes+6)
            charged = np.where((prices>0)&(h<horizon),810000//np.maximum(prices,1)*prices,0)
            eq(d['follow_mac'][:,:,t,:,h-1],charged)
            eq(d['follow_hash'][:,:,t,:,h-1].any(-1),charged>0)
        if m>1:
            alts = d['trial'][:,:,t]
            eq(np.isfinite(alts).all(-1),valid[...,9,:])
            eq(np.take_along_axis(alts,chosen[...,9:10,None],axis=-2)[...,0,:],d['test_loss'][:,:,t,9])
        eq(np.take_along_axis(truth[...,0,:],chosen[...,:1,None],axis=-2)[...,0,:],
           d['test_loss'][:,:,t,0])
    size = d['width'][...,1:3]
    fees = 1200*size*(size+6)
    count = np.where(fees==0,0,810000//np.maximum(fees,1))
    eq(d['updates'],count)
    eq(d['mac'],count*fees)
    assert (d['mac']<=810000).all()
    price = 1200*width*(width+6)
    for i in range(2):
        eq(d['tail_mac'][:,:,i],price*(810000//price))
        last = a[:,:,5,0]
        next_hash = np.take_along_axis(d['follow_hash'][:,:,5,:,i],last[...,None,None],axis=-2)
        eq(next_hash[...,0,:],d['tail_hash'][:,:,i,0])
        future = np.take_along_axis(d['truth'][:,:,5,:,i+1],last[...,None,None],axis=-2)
        eq(future[...,0,:],d['test_loss'][:,:,6+i,0])
    assert np.isfinite(d['test_loss']).all()
    for c in range(2):
        eq(np.isfinite(d['reports'][...,c,:,:]).all(-1),d['valid'])
    eq(d['context'][...,:4],d['prior'])
    eq(d['context'][...,4],d['width'][...,0]/9)
    eq(d['context'][...,5],d['archive']>=0)
    eq(d['context'][...,6],d['valid'][...,3])
    num = d['seeds'][:,1,None,None]
    expected = ((num&4)>0)^(((num&8)>0)&(np.arange(6)>=3))
    eq(d['bad'],np.broadcast_to(expected,d['bad'].shape))
    observed = np.take_along_axis(weighted(d['reports']),a[...,None,None],axis=-1)[...,0]
    errors = abs(observed-weighted(d['feedback'])[...,None])
    e = np.pad(errors,((0,0),(0,0),(2,0),(0,0),(0,0)))
    for lag in (1,2):
        c = 2*(lag-1)
        for k in (0,1):
            eq(d['history'][...,k,c],e[:,:,2-lag:8-lag,:,k])
            eq(d['history'][...,k,c+1],e[:,:,2-lag:8-lag,:,1-k])
        eq(d['history'][:,:,:lag,:,:,4+lag-1],0)
        eq(d['history'][:,:,lag:,:,:,4+lag-1],1)


def inputs(reports,widths,context):
    feat = np.empty((*widths.shape,19))
    feat[...,:2] = reports-reports[...,:1,:]
    feat[...,2] = widths/9
    feat[...,3:6] = np.eye(4)[:,1:]
    feat[...,6:8] = reports[...,:1,:]
    feat[...,8:] = context[...,None,:]
    return feat


def replay_fit(d,w):
    y = weighted(d['truth'])
    delta = (y[...,:1,:]-y)
    ratings = d['reports'][...,0,:,:,:].copy()
    abs_error = np.nanmean(abs(weighted(ratings)-y[...,None,:,0]),axis=-1)
    for k in np.ndindex(d['bad'].shape):
        v = np.flatnonzero(d['valid'][k][0])
        raw = ratings[k][d['bad'][k]]
        raw[v] = raw[np.r_[v[1:],v[:1]]]
    valid = np.broadcast_to(d['valid'],ratings.shape[:-1]).copy()
    valid[...,0] = False
    xs = inputs(ratings,np.broadcast_to(d['width'],valid.shape),d['context'])[valid]
    ys = np.broadcast_to(delta[...,None,:,:],(*valid.shape,3))[valid]
    for bank,x,tgt in [(0,d['history'].reshape(-1,6),abs_error.ravel()),(1,xs,ys)]:
        for j in range(3):
            prefix = f'{bank}_{j}_'
            close(w[prefix+'center'],x.mean(0))
            close(w[prefix+'scale'],np.maximum(x.std(0),1e-8))
            r = np.random.default_rng(242001+j)
            hidden = r.normal(0,1/np.sqrt(x.shape[-1]),(x.shape[-1],48))
            eq(w[prefix+'hidden'],hidden)
            z = ((x-x.mean(0))/w[prefix+'scale']).clip(-6,6)
            phi = np.c_[np.ones(len(z)),z,np.tanh(z@hidden)]
            coef = w[prefix+'head']
            np.testing.assert_allclose(phi.T@(phi@coef-tgt)+2*coef,0.,atol=1.e-10,rtol=0.)


def predict(x,w,bank):
    est = []
    for j in range(3):
        prefix = f'{bank}_{j}_'
        z = ((x-w[prefix+'center'])/w[prefix+'scale']).clip(-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
        est.append(phi@w[prefix+'head'])
    pred = np.mean(est,axis=0)
    if bank:
        pred[...,0,:] = 0.
    return pred


def replay_actions(d,w):
    estimated = predict(d['history'],w,0)
    close(estimated,d['gate'])
    sid = d['gate'].argmin(-1)
    sid[...,1] = 0
    sid[...,2] = 2
    sid[...,3] = d['history'][...,3,:,0].argmin(-1)
    eq(sid,d['source'])
    reports = d['reports']
    mean = reports.mean(-3)
    reported = np.where((sid==2)[...,None,None],mean,
                        np.where((sid==1)[...,None,None],reports[...,1,:,:],reports[...,0,:,:]))
    close(predict(inputs(reported,d['width'],d['context']),w,1),d['pred'])
    x = inputs(mean[...,0,:,:],d['width'][...,0,:],d['context'][...,0,:])
    close(predict(x,w,1),d['mean_pred'])
    for j,mode in enumerate(MODES):
        for t in range(6):
            valid = d['valid'][:,:,t,j].copy()
            if mode=='nogrow':
                valid[...,2] = False
            if mode in ('blocked','norollback'):
                valid[...,3] = False
            h = min(6-t,3) if mode=='short' else 3
            score = d['pred'][:,:,t,j,:,:h].sum(-1)-.00025*(np.arange(4)>0)
            action = np.where(valid,score,-np.inf).argmax(-1)
            if j>=9 and t<3:
                action[:] = 1 if t<2 else 2
            if mode in ('K','F'):
                action[:] = int(mode=='F')
            eq(action,d['action'][:,:,t,j])
    for key in ('after','context','valid','reports','history','feedback','gate','action','law',
                'motor','pred','archive','previous','code','trial','test_loss','source'):
        eq(d[key][:,0,:3],d[key][:,1,:3])
        eq(d[key][:,1,:5],d[key][:,2,:5])
    eq(d['after'][:,:,:3,9],d['after'][:,:,:3,10])
    eq(d['action'][:,:,2,9:],2)
    eq(d['action'][:,:,:4,0],d['action'][:,:,:4,4])


def budgets(d,r,names):
    eq(d['follow_mac'].sum(),r['continuation_mac'])
    for i,mode in enumerate(names):
        a = d['action'][...,i]
        mac = d['mac'][...,i,:]
        eq(mac.sum()+d['tail_mac'][...,i].sum(),r['train_mac'][mode])
        billed = mac[...,0][a==1].sum()+mac[...,1][a==2].sum()
        eq(mac.sum()-billed,r['discarded_mac'][mode])

def family(diffs,report):
    assert set(diffs)==set(report) and len(diffs)==11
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
        floor = min(1.,max(floor,p[k]*(11-j)))
        np.testing.assert_allclose(floor,report[k]['holm'],rtol=1.e-7,atol=0.)
        votes[k] = bool(votes[k] and floor<=.05)
        assert votes[k]==report[k]['passed']
    return votes


def metrics(d,r):
    a = d['action']
    costs = weighted(d['test_loss'])+.00025*np.pad(a>0,((0,0),(0,0),(0,2),(0,0)),constant_values=True)
    budgets(d,r,MODES)
    diffs = {}
    for i,mode in enumerate(MODES):
        eq(np.bincount(a[...,i].ravel(),minlength=4),r['counts'][mode])
        close(costs[...,i].mean(),r['J'][mode])
        close(d['test_loss'][...,i,1].mean(),r['old'][mode])
        if i in range(1,9):
            diffs[mode] = costs[...,i].mean((1,2))-costs[...,0].mean((1,2))
    truth = weighted(d['truth'])
    local = truth.sum(-1)+.00025*(np.arange(4)>0)
    err = np.nanmean(abs(weighted(d['reports'][...,0,:,:,:])-truth[...,None,:,0]),axis=-1)
    source = d['source'][...,0]
    picked = np.where(source==0,err[...,0],err[...,1])
    close(picked.mean(),r['error']['full'])
    close(err.mean(),r['error']['random'])
    diffs['signal'] = (err.mean(-1)-picked).mean((1,2))
    clean = source!=d['bad']
    switched = d['bad'][:,0,3]!=d['bad'][:,0,0]
    for key,mask in [('switch',switched),('stable',~switched)]:
        eq(mask.sum(),r[key]['n'])
        close(clean[mask].mean((0,1)),r[key]['clean_by_step'])
        for i,name in enumerate(MODES):
            close(costs[mask,...,i].mean(),r[key]['J'][name])
    alt = np.nanargmin(.00025*(np.arange(4)>0)-d['mean_pred'].sum(-1),axis=-1)
    eq((alt!=a[...,0]).sum(),r['regret']['disagree'])
    gap = local-np.nanmin(local,axis=-1,keepdims=True)
    full = np.take_along_axis(gap,a[...,:1],axis=-1)[...,0]
    mean = np.take_along_axis(gap,alt[...,None],axis=-1)[...,0]
    diffs['regret'] = (mean-full).mean((1,2))
    close([full.mean(),mean.mean()],[r['regret']['full'],r['regret']['mean']])
    damage = (weighted(d['trial'][:,0,2,2])+.00025)-(weighted(d['trial'][:,0,2,1])+.00025)>.00025
    effects = (costs[:,:,3:,10]-costs[:,:,3:,9]).mean(-1)
    diffs['damage'] = np.where(damage,effects.mean(1),np.nan)
    votes = family(diffs,r['tests'])
    again = a[:,:,3:,9]
    parent = d['after'][:,:,1,9]
    initial = np.all(d['after'][:,:,3,9]==parent,axis=-1)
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
    eq(g.sum((0,1)),r['growth']['full_by_step'])
    eq((a[...,4]==2).sum((0,1)),r['growth']['short_by_step'])
    opt = np.nanargmin(local,axis=-1)
    for k,selected,action,reference,contrast in [('growth',g,2,1,'beats_F'),('rollback',p,3,0,'beats_K')]:
        eq([selected.sum(),(opt[selected]==action).sum(),(opt[~selected]==action).sum(),
            (local[...,action][selected]<local[...,reference][selected]).sum()],
           [r[k][q] for q in ('chosen','best','missed',contrast)])
    eq(d['valid'][...,0,3].sum(),r['rollback']['available'])
    cover = dict(growth=g.any((1,2)).sum(),rollback=p.any((1,2)).sum(),sustained=stable[damage].any(1).sum())
    safe = d['test_loss'][...,0,1].mean()-d['test_loss'][...,5,1].mean()<=.002
    assert safe==r['safe'] and cover==r['coverage']
    assert all(votes[k] for k in ('signal','regret','mean'))==r['primary']
    practical = bool(all(votes.values()) and min(cover.values())>=12 and safe)
    assert practical==r['practical']
    return practical


def main(p):
    report = json.loads((p/'summary.json').read_text())
    w = read(p/'models.npz')
    eq(report['actions'],list('KFGP'))
    eq(report['modes'],MODES)
    eq(report['seeds'],[242001,242002,242003])
    eq(report['worlds'],[[0,0,1,0,0,0,0,0],[0,0,1,1,1,1,1,1],[0,0,1,1,1,0,0,0]])
    eq([report['training_quota'],report['other_reserve']],[1620000,1200000])
    train = panel(p,243001)
    common(train)
    budgets(train,report['train'],('explore',))
    forced = train['seeds'][:,1]<16
    eq(train['action'][forced,0,:3,0],np.tile([1,1,2],(64,1)))
    replay_fit(train,w)
    print('Training: 128 lines, 2 predictors, 3 seeds, 12 ridge normal equations verified.')
    outcomes = []
    for name,base in [('test',243101),('confirm',243201)]:
        d = panel(p,base)
        common(d)
        replay_actions(d,w)
        outcomes.append(metrics(d,report[name]))
        print(name,d['action'].size,'decisions, matching prefix states, forecasts, 11 tests and Holm verdicts.')
    assert all(outcomes)==report['passed']
    print('End-to-end criterion:',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit24.py RESULTS')
    main(Path(sys.argv[1]))
