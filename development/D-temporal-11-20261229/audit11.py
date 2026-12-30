"""Recompute decisions, metrics, intervals and decisions on hypotheses without torch."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TEN = ROOT/'D-temporal-10-20261229'
if not TEN.exists():
    TEN = ROOT/'time10'
spec = importlib.util.spec_from_file_location('audit10',TEN/'audit10.py')
a10 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a10)
a8 = a10.a8
a4 = a8.prior
equal = np.testing.assert_array_equal
close = a8.validate
W = ('strong','weak','null')
M = ('stable','single')
P = ('net','w4','w12','w32','paired','one')
SEEDS = range(911101,911114)


def verify_inputs(d,seed,entry):
    # Recover the gate output directly from the 12 observations.
    h = d['history'].reshape(-1,12)
    l,r = a4.recommend(h),a4.recommend(h[:,-3:])
    equal(l,d['L'].ravel())
    equal(r,d['R'].ravel())
    weights = []
    for label,base,k in [('gate',a8.FOUR,seed-70800),('net',TEN,seed-10100)]:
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
    assert a.shape==(3,2,6,64,192) and np.all(a[...,~paid]==-1)
    assert np.isin(a[...,paid],[0,1]).all()
    same = np.arange(192)<=d['S'][:,None]
    for v in (a,d['width']):
        equal(v[:,0][...,same],v[:,1][...,same])
    assert np.isin(d['width'][...,paid],[4,12,32]).all()
    assert not np.any(d['width'][...,~paid])


def verify_actions(d,state,role,w,m,block):
    i,t = np.where(d['buy'])
    low = d['confidence'][i,t]<.75
    tie = d['coin'][i,t]
    prev = d['width'][w,0,i,t]
    current = d['width'][w,m,i,t]
    for p,length in enumerate((current,4,12,32,prev)):
        pick = d['action'][w,m,p,i,t]
        obs = np.where(pick==role[i,t],d['A'][w,i,t],d['B'][w,i,t])
        z = np.where(obs==d['phase'][i,t],1,-3)*np.where(low==(pick==0),1,-1)
        x,rec = a10.windows(z,i,tie)
        label = np.searchsorted([4,12,32],length)
        equal(pick,rec[np.arange(len(i)),label])
        if not p:
            equal(d['action'][w,m,5,i,t],rec[np.arange(len(i)),np.searchsorted([4,12,32],prev)])
            pred = a10.scores(x,state)
            assert np.all(pred.max(1)-pred[np.arange(len(i)),label]<=5e-6)
            near = int(np.sum(np.argmax(pred,axis=1)!=label))
            for k in np.flatnonzero(np.argmax(pred,axis=1)!=label):
                print('Near length tie',block,w,m,i[k],t[k],pred[k],length[k])
    return near


def masks(d):
    dt = np.arange(192)-d['S'][:,None]
    out = {k:(dt>=a)&(dt<a+12) for k,a in [('before',-12),('early',0),('delay',16),
                                        ('middle',32),('later',48),('late',64)]}
    out.update(post=(dt>=0)&(dt<=75),all=np.ones_like(dt,bool))
    return out


def verify_row(actual,expected):
    names = set(expected)-{'block','seed','world'}
    assert set(actual)==names
    close([actual[k] for k in names],[float(expected[k]) for k in names])


def verify_block(d,w,roles):
    readings = d['width'][w]
    paid = d['buy']
    query = paid&(d['confidence']<.75)
    def score(y):
        return (np.where(query,y,d['L'])==d['phase']).astype(int)
    a,b = score(d['A'][w]),score(d['B'][w])
    choices = d['action'][w]==roles[:,None]
    hit = np.where(choices,a,b)
    ref = (a+b)/2
    r = dict(expected_coin=ref.mean()-.15*paid.mean())
    for i,mode in enumerate(M):
        r['gain_'+mode] = (hit[i,0]-ref).mean()
        r['A_'+mode] = choices[i,0,paid].mean()
    for key,g in masks(d).items():
        selected = g&paid
        assert selected.sum()*2==g.sum()
        for i,k in enumerate(M):
            r[f'A_{k}_{key}'] = choices[i,0,selected].mean()
            r[f'accuracy_{k}_{key}'] = hit[i,0,g].mean()
            r[f'width_{k}_{key}'] = readings[i,selected].mean()
        r['D_'+key] = (readings[0,selected]-readings[1,selected]).mean()
        for i,p in enumerate(P):
            r[f'vs_{p}_{key}'] = (hit[1,0,g]-hit[1,i,g]).mean()
    r.update(rise=r['D_delay']-r['D_early'],fall=r['D_delay']-r['D_late'])
    return r


def table(folder,name):
    with (folder/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def audit(folder):
    data = table(folder,'inputs')
    inputs = {int(r['block']):r for r in data}
    assert len(inputs)==len(data)==26
    data = table(folder,'blocks')
    blocks = {(int(r['block']),r['world']):r for r in data}
    assert len(blocks)==len(data)==78
    data = table(folder,'lines')
    lines = {(int(r['seed']),r['world']):r for r in data}
    assert len(lines)==len(data)==39
    observations = {w:[] for w in W}
    near = actions = arrays = 0
    for seed in SEEDS:
        trial = {w:[] for w in W}
        for block in (seed,seed+20000):
            d = a4.data(folder/f'events_{block}.npz')
            arrays += len(d)
            assert int(inputs[block]['seed'])==seed
            state = verify_inputs(d,seed,inputs[block])
            verify_generator(d,block)
            stable = np.tile(d['start'][:,None],192)
            switched = np.array(stable)
            for i,t in enumerate(d['S']):
                switched[i,t:] = 1-stable[i,t:]
            roles = np.stack((stable,switched))
            actions += int(np.sum(d['action']>=0))
            for w,world in enumerate(W):
                for m,role in enumerate(roles):
                    near += verify_actions(d,state,role,w,m,block)
                r = verify_block(d,w,roles)
                verify_row(r,blocks[block,world])
                assert int(blocks[block,world]['seed'])==seed
                trial[world].append(r)
        for w in W:
            first,second = trial[w]
            paired = {k:(first[k]+second[k])/2 for k in first}
            verify_row(paired,lines[seed,w])
            observations[w].append(paired)
    print('Checked',arrays,'arrays,',actions,'paid decisions. Length ties in double precision:',near)
    print('Weights, gate, generator, pre-switch decisions, 26 inputs, 78 block rows and 39 paired rows verified.')
    summary = json.loads((folder/'summary.json').read_text())
    for w in W:
        group = observations[w]
        reported = summary['worlds'][w]
        assert set(reported['estimates'])==set(group[0])
        assert sum(r['D_delay']>0 for r in group)==reported['passing']
        for k,ci in reported['estimates'].items():
            values = np.array([r[k] for r in group])
            se = np.sqrt(((values-values.mean())**2).sum()/156)
            close([ci[j] for j in ('mean','low','high','low90','high90')],
                  values.mean()+se*np.array([0,-2.178813,2.178813,-1.782288,1.782288]))
    q = summary['worlds']['null']['estimates']
    equivalent = lambda e: max(abs(e['low90']),abs(e['high90']))<1.
    null = equivalent(q['D_delay']) and all(abs(q['gain_'+m]['mean'])<=.003 and
                                            abs(q['A_'+m]['mean']-.5)<=.05 for m in M)
    assert null==summary['null_ok']
    for w in W[:2]:
        head = summary['worlds'][w]
        s = head['estimates']
        pos = lambda *keys:min(s[k]['low'] for k in keys)>0
        delay = head['passing']>=10 and pos('D_delay','rise')
        back = equivalent(s['D_late']) and pos('fall')
        quality = pos('vs_paired_delay','vs_one_delay','vs_paired_post')
        primary = null and delay and back
        practical = null and pos('vs_w4_all','vs_w12_all','vs_w32_all')
        assert head['checks']==dict(delay=delay,recovery=back,quality=quality,primary=primary,
                                    practical=practical,benefit=primary and quality)
        assert summary['primary' if w=='strong' else 'transfer']==primary
        if w=='strong':
            assert summary['benefit']==(primary and quality) and summary['practical']==practical
    print('All interval bounds, controls and conclusions verified.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled')
    audit(Path(sys.argv[1]))
