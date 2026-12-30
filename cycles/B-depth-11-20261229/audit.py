"""NumPy audit of archived sufficient statistics, threshold fitting, decisions and inference."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def ci(z):
    values = np.asarray(z,dtype=float)
    assert values.shape==(13,)
    center = values.mean()
    half = 2.178813*np.sqrt(np.sum((values-center)**2)/(12*13))
    return np.array([center,center-half,center+half])


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)


def read(path):
    with np.load(path,allow_pickle=False) as z:
        data = dict(z)
    for a in data.values():
        if a.dtype.kind=='f':
            assert np.isfinite(a).all()
    return data


def returns(d):
    def amount(phase):
        value = d[phase+'_error_saved']-d[phase+'_cost']-d[phase+'_control']
        equal(d[phase],value)
        return value
    return (amount('probe')[...,None]+amount('future'))/np.array([256,4224])


def refit(score,delta,original):
    choices = sorted(np.arange(-50,51)/500,key=lambda b:(abs(b),-b))
    for idx in np.ndindex(original.shape):
        s,d = score[idx],delta[idx]
        order = np.argsort(s)
        limit = np.searchsorted(s[order].astype(float),choices,side='right')
        gain = np.r_[np.cumsum(d[order][::-1])[::-1],0.]
        assert choices[np.argmax(gain[limit])]==original[idx]


def check(seed,root):
    line = read(root/f'line{seed}.npz')
    history = read(root/f'train{seed}.npz')
    probes = read(root/f'probes{seed}.npz')
    assert history['key']==seed-1000 and history['seed']==seed and line['seed']==seed
    assert line['x'].shape==(3,48,14) and history['x'].shape==(2,96,14)
    assert len(set(np.r_[history['fingerprint'],line['fingerprint']].tolist()))==5
    b = float(history['global_bias'])
    equal(b,line['global_bias'])
    assert history['loss'].shape==(400,)
    for name,obj in [('x',history['x']),('y',returns(history))]:
        equal(obj.mean((0,1)),history[name+'_mean'])
        equal(obj.std((0,1)).clip(min=1e-10),history[name+'_std'])
    refit(probes['score'],probes['delta'],line['bias'])
    additional = probes['score'].astype(float)<=b
    equal((probes['delta']*additional).sum(2),line['probe'])
    equal(additional.sum(2)/480,line['probe_control'])
    z = (line['x']-history['x_mean'])/history['x_std']
    h = np.tanh(z@history['0.weight'].T+history['0.bias'])
    v = h@history['2.weight'].T+history['2.bias']
    score = v*history['y_std']+history['y_mean']
    np.testing.assert_allclose(score,line['score'],atol=2.e-7,rtol=0.)
    selected = score>0
    np.testing.assert_array_equal(selected,line['score']>0)
    simple = np.zeros_like(selected)
    simple[...,1] = abs(line['x'][...,2]-line['x'][...,9])>=.10
    np.testing.assert_array_equal(simple,line['simple'])
    reward = returns(line)
    count = selected[:2].reshape(96,2).sum(0)
    policies = dict(global_=np.zeros_like(score),always=np.ones_like(score),simple=simple,
                    permuted=count/96,flip=selected[:,:,[1,0]])
    results = {'vs_'+k.rstrip('_'):(selected.astype(float)-p)*reward for k,p in policies.items()}
    results.update(request=selected,oracle=np.maximum(0,reward),always=reward)
    for name,base in [('added_cost','cost'),('control','control'),('error_saved','error_saved')]:
        results[name] = selected*(line['probe_'+base][...,None]+line['future_'+base])/[256,4224]
    results['probe'] = selected*line['probe'][...,None]/[256,4224]
    results['future'] = selected*line['future']/[256,4224]
    return results, sum(map(len,(line,history,probes)))


def main(root):
    stats = json.loads((root/'summary.json').read_text())
    with (root/'lines.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==156
    get = {(int(r['seed']),r['world'],r['horizon']):r for r in rows}
    assertions = {}
    total = 0
    for seed in range(51001,51014):
        result,n = check(seed,root)
        total += n
        for w,world in zip(('main','base','held','mix'),([0,1],[0],[1],[2])):
            for t,period in zip(('all','short','long'),([0,1],[0],[1])):
                row = get[(seed,w,t)]
                for k,v in result.items():
                    value = v[world][:,:,period].mean()
                    equal(value,float(row[k]))
                    assertions.setdefault((w,t,k),[]).append(value)
    for (w,t,k),values in assertions.items():
        equal(stats['panels'][w][t][k],ci(values))
    def scores(k,w='main',t='all'):
        return np.array(assertions[(w,t,k)])
    def lower(*args):
        return ci(scores(*args))[1]
    both = int(((scores('vs_global')>0)&(scores('vs_permuted')>0)).sum())
    drift = ci(scores('request','held','long')-scores('request','base','long'))
    length = ci(scores('request','held','long')-scores('request','held','short'))
    assert stats['both']==both
    equal(drift,stats['drift'])
    equal(length,stats['length'])
    checks = dict(detection=drift[1]>0 and lower('vs_global','held','long')>0,
                  profit=min(map(lower,['vs_global','vs_always','vs_permuted']))>0 and both>=10,
                  duration=length[1]>0 and lower('vs_flip')>0,
                  practical=lower('vs_simple')>0 and min(lower('vs_global','base'),
                      lower('vs_global','held','short'))>-.0005)
    assert checks==stats['checks']
    assert bool(checks['detection'] and checks['profit'] and checks['duration'])==stats['primary']
    assert all(checks.values())==stats['practical']
    print(total,'archived arrays checked')
    print(13*2*96,'training episodes, normalizers verified')
    print(13*3*48,'test episodes,',13*3*48*128,'test probes, all refitted thresholds reproduced')
    print(13*3*48*2,'scores checked, 0 changed decisions')
    print(len(rows),'rows and',len(assertions),'paired intervals, both counts, contrasts and verdicts verified')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]))
