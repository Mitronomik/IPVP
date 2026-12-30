"""Recompute decisions, metrics, intervals and decisions on hypotheses without torch."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EIGHT = ROOT/'D-temporal-08-20261229'
if not EIGHT.exists():
    EIGHT = ROOT/'time8'
spec = importlib.util.spec_from_file_location('audit08',EIGHT/'audit08.py')
a8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a8)
a4 = a8.prior
equal = np.testing.assert_array_equal
close = a8.validate
W = ('strong','weak','null')
M = ('stable','single','triple')
P = ('net','w4','w12','w32','shift','full')
SEEDS = range(901001,901014)


def verify_inputs(d,seed,entry):
    # Recover the gate output directly from the 12 observations.
    h = d['history'].reshape(-1,12)
    l,r = a4.recommend(h),a4.recommend(h[:,-3:])
    equal(l,d['L'].ravel())
    equal(r,d['R'].ravel())
    weights = []
    for label,base,k in [('gate',a8.FOUR,seed-60700),('net',EIGHT,seed-20200)]:
        path = base/'results'/f'weights_{k}.npz'
        assert int(entry[label+'_seed'])==k
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sha == entry[label+'_sha256']
        assert f'{sha}  results/{path.name}' in (base/'SHA256SUMS').read_text().splitlines()
        weights.append(a4.data(path))
    confidence = a4.forward(weights[0],'agent',a4.embedding(h,l),l==r)[:,0]
    np.testing.assert_allclose(confidence,d['confidence'].ravel(),rtol=0,atol=2e-6)
    digest = hashlib.sha256()
    for k,v in sorted(d.items()):
        digest.update(repr((k,v.shape,v.dtype.str)).encode('ascii')+v.tobytes())
    assert digest.hexdigest()==entry['events']
    return weights[1]


def verify_generator(d,seed):
    # Regenerate exogenous random streams. Check the full joint table in each stratum.
    rng = lambda i:np.random.default_rng([seed,i])
    r = rng(302)
    equal(d['start'].reshape(4,16),np.tile(r.permutation([0,1,0,1])[:,None],16))
    equal(d['S'],np.repeat(r.integers(80,113,4),16))
    equal(d['coin'],r.integers(2,size=(64,192),dtype=np.int8))
    r = rng(306)
    for j,k in [(0,44),(2,140)]:
        equal(d['times'][:,j],np.repeat(r.integers(k,k+9,4),16))
    equal(d['times'][:,1],d['S'])
    equal(d['strong_mask'],np.repeat(rng(305).random((4,192))<.5,16,axis=0))
    paid = d['buy']
    buy_raw = rng(301).random((4,16,192))
    equal(paid.reshape(4,16,192),buy_raw<=np.sort(buy_raw,axis=1)[:,7:8,:])
    assert np.all(np.diff(d['times'],axis=1)>=28)
    L,y = d['L'],d['phase']
    count = lambda x:x.reshape(4,16,192).sum(1)
    for name in ('A','B'):
        z = d[name]
        equal(z[1],np.where(d['strong_mask'],z[0],z[2]))
        assert not np.any((z==L)&(L!=y))
        assert np.isin(z,[0,1,2,3]).all()
    for mask in (paid,~paid):
        assert np.all(count(mask)==8)
        for w in range(3):
            tables = []
            for name in ('A','B'):
                tip = d[name][w]
                assert np.all(count(mask&(tip==y))==6)
                code = (tip==L)+2*(tip==y)
                tables.append([count(mask&(code==c)) for c in range(4)])
            equal(*tables)
        for same in (True,False):
            stratum = mask & ((y==L)==same)
            quota = count(stratum & (d['A'][0]!=y))
            for name in ('A','B'):
                miss = d[name]!=y
                for m in miss:
                    equal(count(m&stratum),quota)
                want = (d['confidence']<.75)==(name=='B')
                equal(count(miss[0]&want&stratum),np.minimum(quota,count(want&stratum)))
    a = d['action']
    assert a.shape==(3,3,6,64,192) and np.all(a[...,~paid]==-1)
    assert np.isin(a[...,paid],[0,1]).all()
    for mode in (1,2):
        before = np.arange(192)<d['times'][:,2-mode,None]
        for k in (0,1,2,3,5):
            equal(a[:,mode,k][:,before],a[:,0,k][:,before])
        equal(a[:,mode,4][:,before.all(0)[None,:].repeat(64,0)],
              a[:,0,4][:,before.all(0)[None,:].repeat(64,0)])
        for k in ('width','disagree'):
            equal(d[k][:,mode][:,before],d[k][:,0][:,before])
    assert np.isin(d['width'][...,paid],[4,12,32]).all()
    assert not np.any(d['width'][...,~paid]) and not np.any(d['disagree'][...,~paid])


def windows(values,row,tie):
    # Input events sorted first by trajectory then by time. Exclude current feedback.
    pos = np.arange(len(row))
    start = np.searchsorted(row,row)
    prefix = np.r_[0,values.cumsum()]
    sums = prefix[np.maximum(start[:,None],pos[:,None]-np.arange(32,-1,-4))]
    blocks = np.diff(sums,axis=1)
    totals = sums[:,-1:]-sums[:,[-2,-4,0]]
    rec = np.where(totals==0,tie[:,None],totals<0)
    x = np.column_stack((blocks/np.sqrt(12),totals/np.sqrt([12,36,96]),np.where(rec,-1,1)))
    return x,rec


def verify_training(state,entry,seed):
    school = int(entry['training_seed'])
    assert school==seed+100000 and school not in SEEDS
    rng = lambda i:np.random.default_rng([school,i])
    r = rng(302)
    r.permutation(np.arange(24)%2)
    r.integers(80,113,24)
    equal(state['coin'],r.integers(2,size=(384,192),dtype=np.int8))
    equal(state['tie'],rng(450).integers(2,size=(384,192),dtype=np.int8))
    buy = rng(301).random((24,16,192))
    paid = (buy<=np.sort(buy,axis=1)[:,7:8]).reshape(384,192)
    z = state['z'].reshape(6,384,192)
    assert np.isin(z,[-3,-1,0,1,3]).all() and np.all((z!=0)==paid)
    assert state['loss'].shape==(1500,) and np.isfinite(state['loss']).all()
    # Check every training example and minibatch using just the logged trace.
    i,t = np.nonzero(paid)
    order = np.argsort(t,kind='stable')
    x,y = [],[]
    for z0 in z:
        a,rec = windows(z0[i,t],i,state['tie'][i,t])
        x.append(a[order].reshape(192,192,14))
        labels = (1-2*rec)*z0[i,t,None]
        y.append(labels[order].reshape(192,192,3))
    X = np.stack(x,axis=1).reshape(-1,14).astype(np.float32)
    Y = np.stack(y,axis=1).reshape(-1,3).astype(np.float32)/3
    h = hashlib.sha256()
    for k,v in [('batches',rng(451).integers(len(X),size=(1500,512))),('x',X),('y',Y)]:
        h.update(repr((k,v.shape,v.dtype.str)).encode('ascii')+v.tobytes())
    assert h.hexdigest()==entry['training_examples']


def scores(x,state):
    def forward(y):
        for k in ['0','2','4']:
            y = y@state[k+'.weight'].T+state[k+'.bias']
            if k!='4':
                y = np.tanh(y)
        return y
    return (forward(x)+forward(-x))*.5


def verify_widths(d,mode,w,role,state):
    i,t = np.where(d['buy'])
    low = d['confidence'][i,t]<.75
    width = d['width'][w,mode]
    tie = d['coin'][i,t]
    # Give each lane its predecessor group's length at the same time and rank.
    by_time = width.T[d['buy'].T].reshape(192,4,8)
    donor = by_time[:,[3,0,1,2],:].reshape(192,32)
    equal(np.sort(donor),np.sort(by_time.reshape(192,32)))
    shifted = np.zeros_like(width)
    shifted.T[d['buy'].T] = donor.ravel()
    near = 0
    for p,which in enumerate((width[i,t],4,12,32,shifted[i,t])):
        addr = d['action'][w,mode,p,i,t]
        obs = np.where(addr==role[i,t],d['A'][w,i,t],d['B'][w,i,t])
        log = np.where(obs==d['phase'][i,t],1,-3)*np.where(low==(addr==0),1,-1)
        x,rec = windows(log,i,tie)
        label = np.searchsorted([4,12,32],which)
        equal(addr,rec[np.arange(len(i)),label])
        if not p:
            equal(d['disagree'][w,mode,i,t],np.any(rec!=addr[:,None],axis=1))
            pred = scores(x,state)
            assert np.all(pred.max(1)-pred[np.arange(len(i)),label]<=5e-6)
            near = int(np.sum(np.argmax(pred,axis=1)!=label))
            for k in np.flatnonzero(np.argmax(pred,axis=1)!=label):
                print('Near length tie',w,mode,i[k],t[k],pred[k],which[k])
    return near


def compare_row(row,x):
    seen = {k for k,v in row.items() if v!=''}-{'seed','world','mode','policy','passed'}
    assert set(x)==seen
    close([float(row[k]) for k in x],list(x.values()))


def audit_rows(folder,inputs,scores,lines):
    all_x,near,near_full = {},0,0
    for seed in SEEDS:
        d = a4.data(folder/f'events_{seed}.npz')
        net = verify_inputs(d,seed,inputs[seed])
        state = a4.data(folder/f'weights_{seed}.npz')
        verify_training(state,inputs[seed],seed)
        verify_generator(d,seed)
        paid = d['buy']
        def correct(tip):
            return np.where(paid&(d['confidence']<.75),tip,d['L'])==d['phase']
        fee = .15*paid.mean()
        for m,mode in enumerate(M):
            role = np.tile(d['start'][:,None],192)
            for s in ([],[1],[0,1,2])[m]:
                for i,t in enumerate(d['times'][:,s]):
                    role[i,t:] = 1-role[i,t:]
            for w,world in enumerate(W):
                ix = seed,world,mode
                table = {}
                near += verify_widths(d,m,w,role,state)
                for p,tag in enumerate(P):
                    act = d['action'][w,m,p]
                    chosen = act==role
                    tip = np.where(chosen,d['A'][w],d['B'][w])
                    if tag=='full':
                        near_full += a8.decisions(d,role,act,tag,net,d['A'][w],d['B'][w],ix)
                    hit = correct(tip)
                    metrics = dict(reward=hit.mean()-fee,rate_A=chosen[paid].mean(),
                                   paid_final=hit[paid].mean())
                    compare_row(scores[ix+(tag,)],metrics)
                    table[tag] = metrics['reward']
                expected = sum(correct(d[k][w]).mean()*.5 for k in ('A','B'))-fee
                width = d['width'][w,m]
                A = d['action'][w,m,0]==role
                diff = d['disagree'][w,m]
                x = dict(reward=table['net'],rate_A=A[paid].mean(),gain=table['net']-expected,
                         expected_coin=expected,width=width[paid].mean(),disagreement=diff[paid].mean())
                x.update({'vs_'+k:table['net']-table[k] for k in P[1:]})
                for k in (4,12,32):
                    x['share'+str(k)] = (width[paid]==k).mean()
                    x['diff'+str(k)] = (width[diff]==k).mean() if diff.any() else 0.
                def store(name,j,delta):
                    a,b = np.arange(64)[:,None],d['times'][:,j,None]+delta+np.arange(12)
                    x['A_'+name] = A[a,b][paid[a,b]].mean()
                    x['width_'+name] = width[a,b][paid[a,b]].mean()
                for j in ([],[1],[0,1,2])[m]:
                    for name,offset in [('before',-12),('early',0),('late',16)]:
                        store(name+str(j+1),j,offset)
                ref = d['times'][:,:,None]+np.arange(12)
                i = np.arange(64)[:,None,None]
                x['A_aligned'] = A[i,ref][paid[i,ref]].mean()
                x['width_aligned'] = width[i,ref][paid[i,ref]].mean()
                compare_row(lines[ix],x)
                x['passed'] = x['vs_shift']>0 and sorted(x['diff'+j] for j in ('4','12','32'))[1]>=.10
                assert lines[ix]['passed']==str(x['passed'])
                all_x[ix] = x
    return all_x,near,near_full


def check_interval(x,saved):
    center = sum(x)/13
    half = 2.178813*np.sqrt(sum((xi-center)**2 for xi in x)/(12*13))
    close([saved[k] for k in ('mean','low','high')],[center,center-half,center+half])
    return center,center-half,center+half


def verify_summary(data,report):
    alarms,checks = [],{}
    for w in W:
        for m in M:
            rows = [data[i,w,m] for i in SEEDS]
            cell = report['cells'][w][m]
            bounds = {k:check_interval([r[k] for r in rows],cell['estimates'][k])
                      for k in rows[0] if k!='passed'}
            assert bounds.keys()==cell['estimates'].keys()
            n = sum(int(r['passed']) for r in rows)
            assert cell['passing']==n
            if w=='null':
                warn = abs(bounds['gain'][0])>.003 or abs(.5-bounds['rate_A'][0])>.05
                assert warn==cell['warning']
                alarms.append(warn)
            elif m=='stable':
                checks[w] = dict(stable_guard=bounds['vs_w32'][1]>-.002)
            elif m=='triple':
                checks[w]['passing'] = n>=10
                for key in ('gain','vs_shift','vs_w4','vs_w12','vs_w32'):
                    checks[w][key] = bounds[key][1]>0
        delta = [data[i,w,'stable']['width_aligned']-data[i,w,'triple']['width_aligned'] for i in SEEDS]
        shorter = check_interval(delta,report['shortening'][w])[1]>0
        if w!='null':
            checks[w]['shortening'] = shorter
    assert (not any(alarms))==report['null_ok']
    for w,k in [('strong','primary'),('weak','transfer')]:
        checks[w]['null_ok'] = not any(alarms)
        assert checks[w]==report['checks'][w] and all(checks[w].values())==report[k]


def evaluate(folder):
    def csv_table(name,fields,expected):
        with (folder/(name+'.csv')).open(newline='') as f:
            rows = list(csv.DictReader(f))
        def key(r):
            return (int(r['seed']),)+tuple(r[k] for k in fields) if fields else int(r['seed'])
        keyed = {key(r):r for r in rows}
        assert len(rows)==len(keyed)==expected
        return keyed
    inputs = csv_table('inputs',(),13)
    scores = csv_table('metrics',('world','mode','policy'),702)
    lines = csv_table('lines',('world','mode'),117)
    data,near,near_full = audit_rows(folder,inputs,scores,lines)
    verify_summary(data,json.loads((folder/'summary.json').read_text()))
    print('Independent NumPy verification of 159744 base cases and 4313088 paid decisions.')
    print('2875392 training examples, 702 policy scores, 117 contrasts, intervals and all verdicts verified.')
    print('Tolerance for confidence 2e-6, logit direction 5e-6, rewards 1e-12.')
    print('Length and full address deviations in float64 within logit tolerance:',near,near_full)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise ValueError('python3 audit10.py RESULTS')
    evaluate(Path(sys.argv[1]))
