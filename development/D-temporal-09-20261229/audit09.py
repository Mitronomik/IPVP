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
P = ('full','blind','balanced','coin','A','B')
SEEDS = range(890901,890914)


def verify_inputs(d,seed,entry):
    # Recover the gate output directly from the 12 observations.
    h = d['history'].reshape(-1,12)
    l,r = a4.recommend(h),a4.recommend(h[:,-3:])
    equal(l,d['L'].ravel())
    equal(r,d['R'].ravel())
    weights = []
    for label,base,k in [('gate',a8.FOUR,seed-50600),('net',EIGHT,seed-10100)]:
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
    for m in (1,2):
        before = np.arange(192)<d['times'][:,2-m,None]
        equal(a[:,m][:,:,before],a[:,0][:,:,before])


def rule(d,act,tip):
    # Prefix sums within paid steps. First discard all evidence at and after the decision.
    i,t = np.nonzero(d['buy'])
    choice,low,correct = act[i,t],d['confidence'][i,t]<.75,tip[i,t]==d['phase'][i,t]
    contribution = np.where(correct,1,-3)*np.where(low==(choice==0),1,-1)
    prefix = np.r_[0,np.cumsum(contribution)]
    pos = np.arange(len(i))
    prior = prefix[pos]-prefix[np.maximum(pos-12,i.searchsorted(i))]
    equal(choice,np.where(prior>0,0,np.where(prior<0,1,d['coin'][i,t])))


def metrics(d,mode,tip,chosen):
    paid = d['buy']
    final = np.where(paid & (d['confidence']<.75),tip,d['L'])
    good = final==d['phase']
    x = dict(paid=paid.sum(),paid_final=good[paid].mean(),rate_A=chosen[paid].mean(),
             accuracy=good.mean(),reward=(good.sum()-.15*paid.sum())/paid.size)
    if mode=='stable':
        return x
    # Explicit row and time indices rather than boolean masks over the timeline.
    def share(start,n):
        ix = (np.arange(64)[:,None],start[:,None]+np.arange(n))
        return chosen[ix][paid[ix]].mean()
    if mode=='single':
        x.update(before=share(d['S']-48,48),early=share(d['S'],16),
                 late=share(np.full(64,144),48))
        x['recovery'] = x['late']-x['early']
    for j in ([2] if mode=='single' else [1,2,3]):
        t = d['times'][:,j-1]
        x[f'early{j}'],x[f'late{j}'] = share(t,12),share(t+16,12)
        x[f'recovery{j}'] = x[f'late{j}']-x[f'early{j}']
    return x


def compare_row(row,x):
    seen = {k for k,v in row.items() if v!=''}-{'seed','world','mode','policy','passed'}
    assert set(x)==seen
    close([float(row[k]) for k in x],list(x.values()))


def audit_rows(folder,inputs,scores,lines):
    all_x,near = {},0
    for seed in SEEDS:
        d = a4.data(folder/f'events_{seed}.npz')
        net = verify_inputs(d,seed,inputs[seed])
        verify_generator(d,seed)
        for m,mode in enumerate(M):
            role = np.tile(d['start'][:,None],192)
            for s in ([],[1],[0,1,2])[m]:
                for i,t in enumerate(d['times'][:,s]):
                    role[i,t:] = 1-role[i,t:]
            for w,world in enumerate(W):
                ix = seed,world,mode
                table = {}
                for p,tag in enumerate(P):
                    act = d['action'][w,m,p]
                    chosen = act==role
                    tip = np.where(chosen,d['A'][w],d['B'][w])
                    if tag=='balanced':
                        rule(d,act,tip)
                    else:
                        near += a8.decisions(d,role,act,tag,net,d['A'][w],d['B'][w],ix)
                    table[tag] = metrics(d,mode,tip,chosen)
                    compare_row(scores[ix+(tag,)],table[tag])
                x = table['full'].copy()
                expected = .5*(table['A']['reward']+table['B']['reward'])
                x.update(gain=x['reward']-expected,expected_coin=expected)
                x.update({'vs_'+k:x['reward']-table[k]['reward'] for k in P[1:]})
                compare_row(lines[ix],x)
                if mode=='single':
                    x['passed'] = bool(min(x['gain'],x['vs_blind'])>=.005 and
                                       min(x['before'],x['late'])>=.60 and x['recovery']>=.15)
                    assert lines[ix]['passed']==str(x['passed'])
                else:
                    assert lines[ix]['passed']==''
                all_x[ix] = x
    return all_x,near


def check_interval(x,saved):
    center = sum(x)/13
    half = 2.178813*np.sqrt(sum((xi-center)**2 for xi in x)/(12*13))
    close([saved[k] for k in ('mean','low','high')],[center,center-half,center+half])
    return center,center-half,center+half


def verify_summary(data,report):
    warnings,shifts,one,diffs,declines = [],{},{},{},{}
    for w in W:
        diffs[w] = {}
        for m in M:
            rows = [data[i,w,m] for i in SEEDS]
            cell = report['cells'][w][m]
            bounds = {k:check_interval([r[k] for r in rows],cell['estimates'][k])
                      for k in rows[0] if k not in ('passed','paid')}
            assert bounds.keys()==cell['estimates'].keys()
            diffs[w][m] = bounds['vs_balanced']
            if w=='null':
                warn = abs(bounds['gain'][0])>.003 or abs(.5-bounds['rate_A'][0])>.05
                assert warn==cell['warning']
                warnings.append(warn)
            if m=='single':
                n = sum(r['passed'] for r in rows)
                valid = all(bounds[k][1] > (.5 if k in ('before','late') else 0)
                            for k in ['gain','vs_blind','before','late','recovery'])
                one[w] = n>=10 and valid
                assert n==cell['passing'] and valid==cell['lower_bounds'] and one[w]==cell['passed']
            if m=='triple':
                after = [(bounds['recovery'+j][1]>0 and bounds['late'+j][1]>.5) for j in '123']
                shifts[w] = all(after) and min(bounds['gain'][1],bounds['vs_blind'][1])>0
                assert after==cell['shifts'] and shifts[w]==cell['passed']
        change = [data[i,w,'stable']['vs_balanced']-data[i,w,'triple']['vs_balanced'] for i in SEEDS]
        declines[w] = check_interval(change,report['stable_minus_triple'][w])[1]>0
    clean = not any(warnings)
    assert clean==report['null_ok']
    assert report['primary']==(clean and one['weak'])
    assert report['replication']==(clean and one['strong'])
    wins = 0
    for w in W[:2]:
        assert report['adaptation'][w]==(clean and shifts[w])
        assert report['declines'][w]==(clean and declines[w])
        for m in M:
            _,lo,hi = diffs[w][m]
            label = 'uncertain'
            if lo>0:
                label = 'full'
            if hi<0:
                label = 'balanced'
            if not clean:
                label = 'blocked'
            assert report['comparison'][w][m]==label
            wins += label=='full'
    assert report['uniform']==(wins==6)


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
    data,near = audit_rows(folder,inputs,scores,lines)
    verify_summary(data,json.loads((folder/'summary.json').read_text()))
    print('Independent NumPy verification of 159744 base cases and 4313088 paid decisions.')
    print('702 policy scores, 117 contrasts, intervals and all verdicts verified.')
    print('Tolerance for confidence 2e-6, logit direction 5e-6, rewards 1e-12.')
    print('Address deviations in float64 within logit tolerance:',near)


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise ValueError('python3 audit09.py RESULTS')
    evaluate(Path(sys.argv[1]))
