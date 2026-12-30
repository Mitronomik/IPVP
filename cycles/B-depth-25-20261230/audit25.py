"""Audit B-depth-25 from the frozen files. No imports from the simulator."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import ttest_1samp

MODES = ('full','without','repeat','alwaysV','threshold','mean','F')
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
        eq(np.isfinite(d['first'][...,c,:,:]).all(-1),d['valid'])
        eq(np.isfinite(d['repeat'][...,c,:,:]).all(-1),d['valid']&(d['plan'][...,None]!=3))
        eq(np.isfinite(d['cf_repeat'][...,c,:,:]).all(-1),d['valid'][...,0,:])
    eq(np.isfinite(d['check']).all(-1),d['plan']==3)
    assert np.isnan(d['check'][d['plan']!=3]).all()
    assert np.isnan(d['repeat'][d['plan']==3]).all()
    assert np.isfinite(d['cf_check']).all()
    v = d['plan'][...,0]==3
    eq(d['cf_check'][v],d['check'][...,0,:][v])
    eq(d['cf_repeat'][~v],d['repeat'][...,0,:,:,:][~v])
    eq(d['probes'],80*d['valid'].sum(-1)+40)
    assert (d['probes']<=360).all()
    eq(d['context'][...,4],d['width'][...,0]/9)
    eq(d['context'][...,5],d['archive']>=0)
    eq(d['context'][...,6],d['valid'][...,3])
    initial = d['regime'][...,None]%2
    swap = (d['regime'][...,None]>=2)&(np.arange(6)>=3)
    eq(d['bad'],np.where(swap,initial,1-initial))
    observed = np.take_along_axis(weighted(d['first']),a[...,None,None],axis=-1)[...,0]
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


def predict(x,w,bank):
    models = []
    for i in range(3):
        prefix = bank+str(i)+'_'
        z = np.clip((x-w[prefix+'center'])/w[prefix+'scale'],-6,6)
        phi = np.concatenate((np.ones_like(z[...,:1]),z,np.tanh(z@w[prefix+'hidden'])),axis=-1)
        models.append(phi@w[prefix+'head'])
    return np.mean(models,axis=0)


def before_check(d):
    lag = d['lag']
    rank = np.argsort(lag,axis=-1,kind='stable')
    ratings = np.nan_to_num(weighted(d['first']))
    r = np.take_along_axis(ratings,rank[...,None],axis=-2)
    prev = np.take_along_axis(d['history'],rank[...,None],axis=-2)[...,0,:]
    return np.concatenate([d['width']/9,r[...,0,:],r[...,1,:],abs(r[...,0,:]-r[...,1,:]),
                           np.sort(lag,axis=-1),prev],axis=-1)


def action(x,w):
    guess = predict(x,w,'base_1_').sum(-1)-.00025*(np.arange(4)>0)
    guess[...,0] = 0.
    return np.nanargmax(guess,axis=-1)


def options(d,w):
    close(d['lag'],predict(d['history'],w,'base_0_'))
    neutral = w['base_1_0_center'][8:12]
    eq(d['context'][...,:4],np.broadcast_to(neutral,d['context'][...,:4].shape))
    first = d['first'][...,0,:,:,:]
    average = (first+d['cf_repeat'])/2
    v = abs(weighted(first[...,0,:])-weighted(d['cf_check'])[...,None]).argmin(-1)
    r = d['lag'][...,0,:].argmin(-1)
    for k,index,raw in ((0,v,first),(1,r,average)):
        eq(d['cf_source'][...,k],index)
        report = np.where(index[...,None,None]==1,raw[...,1,:,:],raw[...,0,:,:])
        x = inputs(report,d['width'][...,0,:],d['context'][...,0,:])
        eq(action(x,w),d['options'][...,k])
    eq(d['cf_source'][...,2],-1)
    eq(d['options'][...,2],0)


def replay_fit(d,w):
    x = before_check(d).reshape(-1,24)
    q = weighted(d['truth']).sum(-1)+.00025*(np.arange(4)>0)
    costs = np.take_along_axis(q,d['options'],axis=-1)
    target = (q[...,1,None]-costs).reshape(-1,3)
    for j in range(3):
        prefix = f'gate_{j}_'
        close(w[prefix+'center'],x.mean(0))
        close(w[prefix+'scale'],np.maximum(x.std(0),1e-8))
        r = np.random.default_rng(253501+j)
        hidden = r.normal(0,1/np.sqrt(24),(24,48))
        eq(w[prefix+'hidden'],hidden)
        z = ((x-x.mean(0))/w[prefix+'scale']).clip(-6,6)
        phi = np.c_[np.ones(len(z)),z,np.tanh(z@hidden)]
        coef = w[prefix+'head']
        np.testing.assert_allclose(phi.T@(phi@coef-target)+2*coef,0.,atol=1.e-10,rtol=0.)
    gap = abs(np.diff(weighted(d['first'][...,0,:,0,:]),axis=-1))[...,0]
    scores = [np.where(gap>c,costs[...,0],q[...,1]).mean() for c in w['grid']]
    close(scores,w['costs'])
    eq(w['threshold'],w['grid'][np.argmin(scores)])


def replay_actions(d,w):
    close(predict(before_check(d),w,'gate_'),d['pred'])
    pred = d['pred']
    scores = np.concatenate([np.zeros_like(pred[...,:1]),pred[...,::-1]],axis=-1)
    plans = d['plan']
    eq(scores[...,0,:].argmax(-1),plans[...,0])
    eq(scores[...,1,:3].argmax(-1),plans[...,1])
    gap = abs(np.diff(weighted(d['first'][...,4,:,0,:]),axis=-1))[...,0]
    eq(3*(gap>w['threshold']),plans[...,4])
    for k,c in ((2,2),(3,3),(5,4),(6,0)):
        eq(plans[...,k],c)
    checked = abs(weighted(d['first'][...,0,:])-weighted(d['check'])[...,None]).argmin(-1)
    lag = d['lag'].argmin(-1)
    source = np.select([plans==3,plans==2,plans==4],[checked,lag,2],default=-1)
    eq(source,d['source'])
    report = np.where((plans==3)[...,None,None,None],d['first'],(d['first']+d['repeat'])/2)
    picked = np.where((source==1)[...,None,None],report[...,1,:,:],report[...,0,:,:])
    picked = np.where((source==2)[...,None,None],report.mean(-3),picked)
    x = inputs(picked,d['width'],d['context'])
    eq(np.where(plans<2,1-plans,action(x,w)),d['action'])
    eq(d['regime'],np.tile(np.arange(4),(128,1)))
    for key in ('after','context','valid','first','repeat','check','history','feedback','lag','action',
                'law','motor','pred','archive','previous','code','test_loss','source','plan'):
        eq(d[key][:,:2,:3],d[key][:,2:,:3])


def budgets(d,r,names):
    eq(d['follow_mac'].sum(),r['continuation_mac'])
    for i,mode in enumerate(names):
        a = d['action'][...,i]
        eq(d['probes'][...,i].sum(),r['probes'][mode])
        mac = d['mac'][...,i,:]
        eq(mac.sum()+d['tail_mac'][...,i].sum(),r['train_mac'][mode])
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


WORLDS = ['stable0','stable1','swap0','swap1']


def metrics(d,r):
    actions = d['action']
    costs = weighted(d['test_loss'])+.00025*np.pad(actions>0,((0,0),(0,0),(0,2),(0,0)),constant_values=True)
    budgets(d,r,MODES)
    diffs = {}
    for i,mode in enumerate(MODES):
        eq(np.bincount(actions[...,i].ravel(),minlength=4),r['counts'][mode])
        eq(np.bincount(d['plan'][...,i].ravel(),minlength=5),r['routes'][mode])
        close(costs[...,i].mean(),r['J'][mode])
        for b,name in enumerate(WORLDS):
            close(costs[:,b,:,i].mean(),r['world_J'][name][mode])
        if i:
            diffs[mode] = costs[...,i].mean((1,2))-costs[...,0].mean((1,2))
    q = weighted(d['truth']).sum(-1)+.00025*(np.arange(4)>0)
    act = actions[...,0]
    plan = d['plan'][...,0]
    gain = d['pred'][...,0,:]
    repeat = d['options'][...,1]
    alt = np.where(gain[...,1]>np.maximum(0.,gain[...,2]),repeat,np.where(gain[...,2]>0,0,1))
    value = np.take_along_axis(q,act[...,None],axis=-1)[...,0]
    minimum = np.nanmin(q,axis=-1)
    full = value-minimum
    without = np.take_along_axis(q,alt[...,None],axis=-1)[...,0]-minimum
    diffs['local'] = (without-full).mean((1,2))
    eq((act!=alt).sum(),r['regret']['changed'])
    close([full.mean(),without.mean()],[r['regret']['full'],r['regret']['without']])
    for b in range(2):
        diffs[WORLDS[b]] = .002+costs[:,b,:,6].mean(1)-costs[:,b,:,0].mean(1)
    votes = family(diffs,r['tests'])
    for k,mask,loss in (
        ('direct',(plan<2)&(full>0),full),
        ('harm',((act==2)|(act==3))&(value>q[...,1]),value-q[...,1]),
        ('delay',(act==0)&(value>q[...,1]),value-q[...,1]),
        ('missed',(act!=2)&(np.nanargmin(q,axis=-1)==2),value-q[...,2])):
        eq(mask.sum(),r[k]['n'])
        eq(mask.any((1,2)).sum(),r[k]['lines'])
        close(loss[mask].sum(),r[k]['total'])
    for code,key in [(3,'V'),(2,'R')]:
        eq(((plan==code)&(d['source'][...,0]==d['bad'])).sum(),r['mismatches'][key])
    coverage = dict(verify=(plan==3).any((1,2)).sum(),direct=(plan<2).any((1,2)).sum())
    assert coverage==r['coverage']
    assert all(votes[k] for k in ('local','without','repeat'))==r['primary']
    practical = bool(all(votes.values()) and min(coverage.values())>=12)
    assert practical==r['practical']
    return practical


def main(p):
    report = json.loads((p/'summary.json').read_text())
    w = read(p/'models.npz')
    eq(w['grid'],[-1.,0,.001,.0025,.005,.01,.02,.04,.08,.16,1e6])
    eq(report['actions'],list('KFGP'))
    eq(report['modes'],MODES)
    eq(report['routes'],['F','K','R','V','mean'])
    eq(report['seeds'],[253501,253502,253503])
    eq(report['worlds'],WORLDS)
    eq([report['training_quota'],report['probe_cap'],report['controller_mac']],[1620000,360,200000])
    train = panel(p,253001)
    common(train)
    budgets(train,report['train'],('explore',))
    forced = train['seeds'][:,1]<16
    eq(train['action'][forced,0,:3,0],np.tile([1,1,2],(64,1)))
    options(train,w)
    replay_fit(train,w)
    print('Training: 128 lines, 3 seeds, 9 ridge normal equations and 11 thresholds verified.')
    print('Threshold:',w['threshold'])
    outcomes = []
    for name,base in [('test',253101),('confirm',253201)]:
        d = panel(p,base)
        eq(d['direction'],1 if name=='test' else -1)
        common(d)
        options(d,w)
        replay_actions(d,w)
        outcomes.append(metrics(d,report[name]))
        print(name,d['action'].size,'decisions, matching prefixes, probe budgets, 9 tests and Holm verdicts.')
    assert all(outcomes)==report['passed']
    print('End-to-end criterion:',report['passed'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B audit25.py RESULTS')
    main(Path(sys.argv[1]))
