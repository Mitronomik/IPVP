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

WORLDS = ('clean','copy','null')
MODES = ('stable','change')
NETS = ('frozen','trained','paired')
LABEL = NETS + ('coin','I','C','rule','repair')


def validate(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)


def recovered(data, seed, row):
    paths = [FOUR/'results'/f'weights_{seed-30400}.npz', SIX/'results'/f'weights_{seed-10100}.npz']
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
    prefix = 'select' if tag == 'frozen' else tag
    for j in ('0','2','4'):
        x = x @ model[prefix+'_'+j+'.weight'].T + model[prefix+'_'+j+'.bias']
        if j != '4':
            x = np.tanh(x)
    return x.ravel()


def decisions(d, w, addr, actions, tag, model):
    # Rebuild history from sorted paid tokens, excluding the current one.
    row, step = np.where(d['buy'])
    choice, tie = actions[row,step], d['coin'][row,step]
    is_i = choice == addr[row,step]
    if tag in ('I','C','coin'):
        if tag == 'coin':
            np.testing.assert_array_equal(tie, choice)
        else:
            assert np.all(is_i == (tag == 'I'))
        return 0
    tip = np.where(is_i,d['I'][w,row,step],d['C'][w,row,step])
    token = 4*choice+(tip == d['L'][row,step])+2*(tip == d['phase'][row,step])
    counts = np.vstack([np.zeros((1,8), int), np.eye(8, dtype=int)[token].cumsum(axis=0)])
    pos = np.arange(len(row))
    start = np.searchsorted(row,row)
    histories = np.stack([counts[pos]-counts[np.maximum(start,pos-span)] for span in (4,12,32)])
    twelve = histories[1].reshape(-1,2,4)
    if tag in ('rule','repair'):
        n = twelve[:,:,2]
        if tag == 'rule':
            n = n+twelve[:,:,0]
        score = (n+1)/(twelve.sum(2)+2)
        want = np.where(score[:,0] == score[:,1],tie,score[:,1] > score[:,0])
        np.testing.assert_array_equal(choice,want)
        return 0
    x = histories.reshape(3,-1,2,4)/np.sqrt([4,12,32])[:,None,None,None]
    x = x.transpose(1,2,0,3)
    a, b = [logits(xx.reshape(len(choice),24),model,tag) for xx in (x,x[:,::-1])]
    strict = np.where(a == b, tie, b > a)
    assert np.all(np.where(choice == 0,a-b,b-a) >= -5.e-6)
    np.testing.assert_array_equal(choice[a == b], tie[a == b])
    return int(np.sum(strict != choice))


def crossover(folder):
    # The two mixed worlds were added after scoring. Keep their audit separate.
    results = json.loads((folder.parent/'cross.json').read_text())
    actions = prior.data(folder.parent/'cross.npz')
    near = 0
    for row in results['lines']:
        seed = row['seed']
        d = prior.data(folder/f'events_{seed}.npz')
        net = prior.data(SIX/'results'/f'weights_{seed-10100}.npz')
        paid = d['buy']
        truth = d['phase']
        delta = np.arange(192)-d['S'][:,None]
        for j,(i,c) in enumerate([(0,1),(1,0)]):
            z = dict(d, I=d['I'][[i]], C=d['C'][[c]])
            for mode in range(2):
                a = actions[str(seed)][j,mode]
                assert (a[~paid]==-1).all() and np.isin(a[paid],[0,1]).all()
                addr = (d['start'][:,None]+mode*(delta>=0))%2
                near += decisions(z,0,addr,a,'frozen',net)
                if mode:
                    use_i = a == addr
                    tip = np.where(use_i,z['I'][0],z['C'][0])
                    correct = np.where(paid & (z['confidence']<.75),tip,z['L']) == truth
                    validate(row[f'reward_{i}{c}'],(correct.sum()-.15*paid.sum())/paid.size)
                    validate(row[f'late_{i}{c}'],use_i[:,144:][paid[:,144:]].mean())
        for key in ('I','C'):
            joint = paid & (truth!=d['L']) & (d[key][1]!=truth)
            assert joint.sum()==row[key+'_joint_errors']
            assert (joint & (d[key][1]==d['L'])).sum()==row[key+'_copies']
        for k,v in row.items():
            if k.startswith('diff_'):
                _,x,y = k.split('_')
                validate(v,row['reward_'+x]-row['reward_'+y])
    for key,r in results['estimates'].items():
        a = np.array([row[key] for row in results['lines']])
        u,h = a.mean(),2.178813*a.std(ddof=1)/np.sqrt(13)
        validate([r['mean'],r['low'],r['high']],[u,u-h,u+h])
    print('Post-hoc crossover: 319488 paid selections, float64 deviations within tolerance:',near)


def evaluate(folder):
    def records(name):
        with (folder/(name+'.csv')).open(newline='') as stream:
            return list(csv.DictReader(stream))

    inputs = {int(r['seed']):r for r in records('inputs')}
    scores = {(int(r['seed']),r['world'],r['mode'],r['policy']):r for r in records('metrics')}
    lines = {(int(r['seed']),r['world'],r['mode'],r['policy']):r for r in records('lines')}
    assert len(inputs)==13 and len(scores)==624 and len(lines)==234
    summary = json.loads((folder/'summary.json').read_text())
    discrepancies = 0
    for seed in range(870701,870714):
        d = prior.data(folder/f'events_{seed}.npz')
        net = prior.data(folder/f'weights_{seed}.npz')
        frozen = recovered(d, seed, inputs[seed])
        paid, L, truth = d['buy'],d['L'],d['phase']
        a = d['action']
        assert a.shape == (3,2,8,64,192)
        assert np.all(a[...,~paid] == -1) and np.isin(a[...,paid],[0,1]).all()
        assert d['switch'].all() and (d['start'].sum()==32)
        assert np.all((d['S'] >= 80) & (d['S'] <= 112))
        delta = np.arange(192)-d['S'][:,None]
        np.testing.assert_array_equal(a[:,0][:,:,delta<0],a[:,1][:,:,delta<0])
        for mask in (paid,~paid):
            assert (mask.reshape(4,16,192).sum(1)==8).all()
            for tip in (d['I'],d['C']):
                assert (((tip == truth)&mask).reshape(3,4,16,192).sum(2) == 6).all()
                np.testing.assert_array_equal(tip[0]==truth,tip[1]==truth)
                assert not np.any((tip[[0,2]]==L) & (L != truth))
        for w,world in enumerate(WORLDS):
            for m,mode in enumerate(MODES):
                role = (d['start'][:,None]+m*(delta>=0))%2
                values = {}
                for p,tag in enumerate(LABEL):
                    acts = a[w,m,p]
                    discrepancies += decisions(d,w,role,acts,tag,frozen if not p else net)
                    ix = (seed,world,mode,tag)
                    use_i = acts == role
                    tip = np.where(use_i,d['I'][w],d['C'][w])
                    correct = np.where(paid & (d['confidence']<.75),tip,L) == truth
                    vals = dict(paid=paid.sum(), paid_sensor=(tip==truth)[paid].mean(),
                                paid_final=correct[paid].mean(), accuracy=correct.mean(),
                                reward=(correct.sum()-.15*paid.sum())/paid.size, rate_I=use_i[paid].mean(),
                                before=use_i[paid & (-48<=delta) & (delta<0)].mean(),
                                early=use_i[paid & (0<=delta) & (delta<16)].mean(),
                                late=use_i[paid & (np.arange(192)>=144)].mean())
                    validate([float(scores[ix][k]) for k in vals],list(vals.values()))
                    values[tag] = vals
                exact = (values['I']['reward']+values['C']['reward'])/2
                for tag in NETS:
                    x = values[tag].copy()
                    x.update(expected_coin=exact,gain=x['reward']-exact,recovery=x['late']-x['early'])
                    x.update({'vs_'+other:x['reward']-r['reward'] for other,r in values.items()})
                    line = lines[seed,world,mode,tag]
                    validate([float(line[k]) for k in x],list(x.values()))
                    passed = x['gain']>=.005 and x['before']>=.6 and x['late']>=.6 and x['recovery']>=.15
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
                if world=='clean' and mode=='change':
                    n = sum(r['passed']=='True' for r in block)
                    lower = all(stats[k]['low'] > v for k,v in zip(('before','late','gain','recovery'),(.5,.5,0,0)))
                    assert report['passing']==n and report['lower_bounds']==lower
                    assert report['passed']==(lower and n>=10)
                    print(tag,n,'of 13, passed:',report['passed'])
                if world=='null':
                    assert report['warning']==(abs(stats['gain']['mean'])>.003 or abs(stats['rate_I']['mean']-.5)>.05)
    print('Independent NumPy verification of 159744 base cases, 3833856 paid selections.')
    print('624 policy scores, 234 network rows, confidence intervals and verdicts verified.')
    print('Confidence tolerance 2e-6, logit sign tolerance 5e-6, reward tolerance 1e-12.')
    print('Float64 address deviations within tolerance:',discrepancies)


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise ValueError('python3 audit07.py RESULTS')
    evaluate(Path(sys.argv[1]))
    crossover(Path(sys.argv[1]))
