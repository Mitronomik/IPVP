"""Audit scores from saved events and weights in NumPy, without training code."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FOUR = ROOT/'D-temporal-04-20261229'
SIX = ROOT/'D-temporal-06-20261229'
if not FOUR.exists():
    FOUR = ROOT/'time4'
if not SIX.exists():
    SIX = ROOT/'time6'
spec = importlib.util.spec_from_file_location('audit04', FOUR/'audit.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)

WORLDS = ('matched','null')
MODES = ('stable','change')
NETS = ('full','blind','hidden')
LABEL = NETS + ('rule','low','coin','A','B')


def validate(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def recovered(data, seed, row):
    paths = [FOUR/'results'/f'weights_{seed-40500}.npz', SIX/'results'/f'weights_{seed-20200}.npz']
    for path, key in zip(paths, ('gate','frozen')):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row[key+'_sha256']
    h = data['history'].reshape(-1,12)
    l, r = prior.recommend(h), prior.recommend(h[:,-3:])
    np.testing.assert_array_equal(l, data['L'].ravel())
    np.testing.assert_array_equal(r, data['R'].ravel())
    scores = prior.forward(prior.data(paths[0]), 'agent', prior.embedding(h,l), l == r)
    np.testing.assert_allclose(scores[:,0], data['confidence'].ravel(), rtol=0, atol=2e-6)
    return prior.data(paths[1])


def logits(x, model, tag):
    prefix = 'select' if tag == 'frozen' else ('full' if tag=='hidden' else tag)
    for j in ('0','2','4'):
        x = x @ model[prefix+'_'+j+'.weight'].T + model[prefix+'_'+j+'.bias']
        if j != '4':
            x = np.tanh(x)
    return x.ravel()


def decisions(d, role, actions, tag, model, left, right, context):
    # Reconstruct each rolling window from prefix totals, excluding the current observation.
    row,step = np.where(d['buy'])
    choice,tie = actions[row,step],d['coin'][row,step]
    is_a = choice==role[row,step]
    if tag in ('A','B','coin'):
        if tag=='coin':
            np.testing.assert_array_equal(tie,choice)
        else:
            assert np.all(is_a==(tag=='A'))
        return 0
    q = 4 if tag=='frozen' else 8
    tip = np.where(is_a,left[row,step],right[row,step])
    token = q*choice+(tip==d['L'][row,step])+2*(tip==d['phase'][row,step])
    if tag in ('full','low','rule'):
        token += 4*(d['confidence'][row,step]<.75)
    counts = np.vstack([np.zeros((1,2*q),int),np.eye(2*q,dtype=int)[token].cumsum(axis=0)])
    pos = np.arange(len(row))
    start = np.searchsorted(row,row)
    histories = np.stack([counts[pos]-counts[np.maximum(start,pos-span)] for span in (4,12,32)])
    twelve = histories[1].reshape(-1,2,q)
    if tag in ('rule','low'):
        if tag=='low':
            z,t = twelve[:,:,6:].sum(2),twelve[:,:,4:].sum(2)
        else:
            z,t = twelve[:,:,::2].sum(2),twelve.sum(2)
        score = (z+1)/(t+2)
        want = np.where(score[:,0]==score[:,1],tie,score[:,1]>score[:,0])
        np.testing.assert_array_equal(choice,want)
        return 0
    x = histories.reshape(3,-1,2,q)/np.sqrt([4,12,32])[:,None,None,None]
    x = x.transpose(1,2,0,3)
    a,b = [logits(xx.reshape(len(choice),6*q),model,tag) for xx in (x,x[:,::-1])]
    strict = np.where(a==b,tie,b>a)
    assert np.all(np.where(choice==0,a-b,b-a)>=-5.e-6)
    for k in np.flatnonzero(strict!=choice):
        print('Near tie',context,tag,'row',row[k],'step',step[k],'choice',choice[k],
              'double precision logits',a[k],b[k],'difference',a[k]-b[k])
    return int(np.sum(strict!=choice))


def check_pairs(d):
    paid,L,truth = d['buy'],d['L'],d['phase']
    for mask in (paid,~paid):
        assert (mask.reshape(4,16,192).sum(1)==8).all()
        counts = []
        for tip in (d['A'],d['B']):
            assert (((tip==truth)&mask).reshape(2,4,16,192).sum(2)==6).all()
            assert not np.any((tip==L)&(L!=truth))
            cell = 2*(tip==truth)+(tip==L)
            counts.append([((cell==k)&mask).reshape(2,4,16,192).sum(2) for k in range(4)])
        np.testing.assert_array_equal(*counts)
        for tip in (d['I'],d['C']):
            assert (((tip==truth)&mask).reshape(2,4,16,192).sum(2)==6).all()
            np.testing.assert_array_equal(tip[0]==truth,tip[1]==truth)
            assert not np.any((tip[0]==L)&(L!=truth))
        for key,high in [('A',True),('B',False)]:
            prefer = (d['confidence']<.75)!=high
            for same in (True,False):
                group = mask & ((truth==L)==same)
                def count(flag):
                    return (flag&group).reshape(4,16,192).sum(1)
                target = count(d['I'][0]!=truth)
                actual = d[key][0]!=truth
                np.testing.assert_array_equal(count(actual),target)
                np.testing.assert_array_equal(count(actual&prefer),np.minimum(count(prefer),target))
    err = (d['C'][1]!=truth)&(L!=truth)
    assert (d['C'][1][err]==L[err]).all()


def check_cross(d, net, row):
    near = 0
    paid = d['buy']
    role = (d['start'][:,None]+(np.arange(192)>=d['S'][:,None]))%2
    assert d['cross'].shape==(4,64,192)
    for act,code in zip(d['cross'],('00','01','10','11')):
        assert (act[~paid]==-1).all() and np.isin(act[paid],[0,1]).all()
        i,c = map(int,code)
        near += decisions(d,role,act,'frozen',net,d['I'][i],d['C'][c],(row['seed'],code))
        sel = act==role
        tip = np.where(sel,d['I'][i],d['C'][c])
        hit = np.where(paid&(d['confidence']<.75),tip,d['L'])==d['phase']
        validate(float(row['reward_'+code]),(hit.sum()-.15*paid.sum())/paid.size)
        validate(float(row['late_'+code]),sel[:,144:][paid[:,144:]].mean())
    for key in ('diff_01_00','diff_01_10','diff_10_00'):
        _,x,y = key.split('_')
        validate(float(row[key]),float(row['reward_'+x])-float(row['reward_'+y]))
    return near


def evaluate(folder):
    def records(name):
        with (folder/(name+'.csv')).open(newline='') as stream:
            return list(csv.DictReader(stream))

    inputs = {int(r['seed']):r for r in records('inputs')}
    scores = {(int(r['seed']),r['world'],r['mode'],r['policy']):r for r in records('metrics')}
    lines = {(int(r['seed']),r['world'],r['mode'],r['policy']):r for r in records('lines')}
    assert len(inputs)==13 and len(scores)==416 and len(lines)==156
    summary = json.loads((folder/'summary.json').read_text())
    discrepancies = 0
    cross = {int(r['seed']):r for r in records('cross')}
    assert len(cross)==13
    for seed in range(880801,880814):
        d = prior.data(folder/f'events_{seed}.npz')
        net = prior.data(folder/f'weights_{seed}.npz')
        frozen = recovered(d, seed, inputs[seed])
        paid, L, truth = d['buy'],d['L'],d['phase']
        a = d['action']
        assert a.shape == (2,2,8,64,192)
        assert np.all(a[...,~paid] == -1) and np.isin(a[...,paid],[0,1]).all()
        assert d['switch'].all() and (d['start'].sum()==32)
        assert np.all((d['S'] >= 80) & (d['S'] <= 112))
        delta = np.arange(192)-d['S'][:,None]
        np.testing.assert_array_equal(a[:,0][:,:,delta<0],a[:,1][:,:,delta<0])
        check_pairs(d)
        discrepancies += check_cross(d,frozen,cross[seed])
        for w,world in enumerate(WORLDS):
            for m,mode in enumerate(MODES):
                role = (d['start'][:,None]+m*(delta>=0))%2
                values = {}
                for p,tag in enumerate(LABEL):
                    acts = a[w,m,p]
                    discrepancies += decisions(d,role,acts,tag,net,d['A'][w],d['B'][w],(seed,world,mode))
                    ix = (seed,world,mode,tag)
                    use_i = acts == role
                    tip = np.where(use_i,d['A'][w],d['B'][w])
                    correct = np.where(paid & (d['confidence']<.75),tip,L) == truth
                    vals = dict(paid=paid.sum(), paid_sensor=(tip==truth)[paid].mean(),
                                paid_final=correct[paid].mean(), accuracy=correct.mean(),
                                reward=(correct.sum()-.15*paid.sum())/paid.size, rate_A=use_i[paid].mean(),
                                before=use_i[paid & (-48<=delta) & (delta<0)].mean(),
                                early=use_i[paid & (0<=delta) & (delta<16)].mean(),
                                late=use_i[paid & (np.arange(192)>=144)].mean())
                    validate([float(scores[ix][k]) for k in vals],list(vals.values()))
                    values[tag] = vals
                exact = (values['A']['reward']+values['B']['reward'])/2
                for tag in NETS:
                    x = values[tag].copy()
                    x.update(expected_coin=exact,gain=x['reward']-exact,recovery=x['late']-x['early'])
                    x.update({'vs_'+other:x['reward']-r['reward'] for other,r in values.items()})
                    line = lines[seed,world,mode,tag]
                    validate([float(line[k]) for k in x],list(x.values()))
                    passed = x['gain']>=.005 and x['vs_blind']>=.005 and x['before']>=.6 and x['late']>=.6 and x['recovery']>=.15
                    assert line['passed'] == str(passed)
    for world in WORLDS:
        for mode in MODES:
            for tag in NETS:
                block = [r for (s,w,m,t),r in lines.items() if (w,m,t)==(world,mode,tag)]
                report = summary[world][mode][tag]
                stats = report['estimates']
                for variable,row in stats.items():
                    x = np.array([float(r[variable]) for r in block])
                    m, half = x.mean(), 2.178813*x.std(ddof=1)/np.sqrt(13)
                    validate([row['mean'],row['low'],row['high']],[m,m-half,m+half])
                if world=='matched' and mode=='change':
                    n = sum(r['passed']=='True' for r in block)
                    lower = all(stats[k]['low'] > v for k,v in zip(('before','late','gain','recovery','vs_blind'),(.5,.5,0,0,0)))
                    assert report['passing']==n and report['lower_bounds']==lower
                    assert report['passed']==(lower and n>=10)
                    print(tag,n,'of 13, passed:',report['passed'])
                if world=='null':
                    assert report['warning']==(abs(stats['gain']['mean'])>.003 or abs(stats['rate_A']['mean']-.5)>.05)
    main = summary['matched']['change']['full']
    assert summary['primary']==(main['passed'] and not any(summary['null'][k]['full']['warning'] for k in MODES))
    assert summary['beats_low']==(main['estimates']['vs_low']['low']>0)
    stats = summary['cross']['estimates']
    for k,r in stats.items():
        a = np.array([float(x[k]) for x in cross.values()])
        u,h = a.mean(),2.178813*a.std(ddof=1)/np.sqrt(13)
        validate([r['mean'],r['low'],r['high']],[u,u-h,u+h])
    assert summary['cross']['passed']==all(stats[k]['low']>0 for k in ('diff_01_00','diff_01_10'))
    print('Independent NumPy verification of 159744 base cases, 2555904 + 319488 paid selections.')
    print('416 policy scores, 156 network rows, confidence intervals and verdicts verified.')
    print('Confidence tolerance 2e-6, logit sign tolerance 5e-6, reward tolerance 1e-12.')
    print('Float64 address deviations within tolerance:',discrepancies)


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise ValueError('python3 audit08.py RESULTS')
    evaluate(Path(sys.argv[1]))
