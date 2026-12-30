"""Descriptive fixed-budget diagnostics and frozen H19 graph transfer."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student
from noise import models

ROOT = Path(__file__).resolve().parent


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def interval(x):
    assert x.shape==(128,)
    h = student.isf(.025,127)*x.std(ddof=1)/np.sqrt(128)
    return [float(x.mean()),float(x.mean()-h),float(x.mean()+h)]


def budget(d):
    # Tariff affects the scheduler additively. Apply the same nonzero price to every measurement.
    q = 1+np.argmin(d['scores'][...,1:]-d['tariff'][:,None,:,1:]+.0006,axis=-1)
    a = d['qaction']
    prices = np.take_along_axis(d['loss'],a,axis=-1)+.00025*(a>0)+.0006
    chosen = np.take_along_axis(prices,q[...,None],axis=-1)[...,0]
    byline = (prices[...,1:]-chosen[...,None]).mean((1,2))
    info = dict(counts=np.bincount(q.ravel(),minlength=4)[1:].tolist(),J=float(chosen.mean()),
                fixed_J=prices[...,1:].mean((0,1,2)).tolist(),
                gain=[interval(z) for z in byline.T])
    return info,dict(route=q,chosen=chosen,fixed=prices[...,1:],gain=byline)


def graph(m,d,w):
    z = m.inputs(np.random.default_rng(202000),24)
    batch = (np.c_[z[:,:2],z[:,4:]][:,None,:],m.channel(z,None,None,-1)[:,None,:])
    nodes,edges = zip(*(m.prev.graph(m.state(n,x),batch) for n,x in zip(d['width'],d['start'])))
    node,edge = np.stack(nodes),np.stack(edges)
    valid = node[...,12:13]
    hidden = np.tanh(node[...,:12]@w['a']+w['b'])*valid
    encoded = np.tanh(hidden@w['self']+(edge@hidden)@w['into']+
                      (edge.swapaxes(-1,-2)@hidden)@w['out']+w['bias'])*valid
    np.testing.assert_allclose(encoded.sum(1)/valid.sum(1),m.prev.encode(node,edge,w,'full'),atol=1.e-14)
    return encoded[:,:6]


def features(m,d,g,measured):
    x,valid = m.node_input(d,'full')
    if not measured:
        x[...,3:] = 0
    return np.concatenate([np.broadcast_to(g[:,None,None],x.shape[:-1]+(8,)),x],axis=-1),valid


def fit(m,d,g):
    self_case = d['cause']==0
    result = []
    for measured in (False,True):
        x,valid = features(m,d,g,measured)
        result.append(m.fit(x[self_case],m.broad(d['target'])[self_case],'node',209004,
                            np.broadcast_to(valid,x.shape[:-1])[self_case].copy()))
    return result


def compare(m,d,g,weights,heads):
    prob = m.heads(d,heads)['dprob'][...,1,:]
    proposed = []
    for measured,w in enumerate(weights):
        x,valid = features(m,d,g,measured)
        proposed.append(np.where(valid,m.forward(w,x)[...,0],-np.inf).argmax(-1))
    loc = np.stack(proposed,axis=-1)
    action = m.repair(prob[...,None,:],loc)
    cost = np.take_along_axis(d['loss'],action,axis=-1)+.00025*(action>0)+d['tariff'][:,None,:,1,None]
    np.testing.assert_array_equal(action[...,0]!=0,action[...,1]!=0)
    mask = d['cause']==0
    correct = ((loc==d['target'][:,None,:,None])&mask[...,None]).sum(1)
    diff = cost[...,0]-cost[...,1]
    result = dict(address=correct.sum((0,1)).tolist(),J=cost.mean((0,1,2)).tolist(),
                  address_gain=interval((correct[...,1]-correct[...,0]).mean(1)),
                  gain=interval(diff.mean((1,2))),gain_self=interval((diff*mask).sum((1,2))/4))
    return result,dict(node=loc,action=action,cost=cost,prob=prob,graph=g)


def main(root,out):
    sys.path.insert(0,str(root))
    import life20 as m
    old = m.OLD/'results/models.npz'
    if hashlib.sha256(old.read_bytes()).hexdigest()!='3b3eabcc9d0ae1b2747d3315f5e1a2b795fe8ffac5167198d2a3b85c87e7223e':
        raise ValueError('H19 models changed')
    w = {k[7:]:v for k,v in read(old).items() if k.startswith('full_0_')}
    out.mkdir(exist_ok=False)
    heads = models(root)
    train = read(root/'results/diagnosis.npz')
    train['start'] = read(root/'results/diagnosis-raw.npz')['start']
    weights = fit(m,train,graph(m,train,w))
    np.savez_compressed(out/'weights.npz',**{str(i)+'_'+k:v for i,row in enumerate(weights) for k,v in row.items()})
    report = {}
    for name in ('test','confirm'):
        info,raw = budget(read(root/'results'/(name+'.npz')))
        report[name] = dict(budget=info)
        np.savez_compressed(out/(name+'-budget.npz'),**raw)
        d = read(ROOT/'inputs'/(name+'.npz'))
        g = graph(m,d,w)
        for setting in ('clean','noisy'):
            x = read(ROOT/'noise'/(name+'-'+setting+'.npz'))
            loss = d['loss'].copy()
            loss[...,8] = x['world_loss']
            info,raw = compare(m,dict(d,alarm=x['alarm'],loss=loss),g,weights,heads)
            report[name][setting]=info
            np.savez_compressed(out/(name+'-'+setting+'.npz'),**raw)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(*[Path(p).resolve() for p in sys.argv[1:]])
