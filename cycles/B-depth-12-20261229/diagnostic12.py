"""Audit selector outputs and profile a post hoc comparison with equal fallback thresholds."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def output(weights,x):
    norm = ((x-weights['x_mean'])/weights['x_std']).astype(np.float32)
    hidden = np.tanh(norm @ weights['0.weight'].T+weights['0.bias'])
    return (hidden @ weights['2.weight'].T+weights['2.bias'])*weights['y_std']+weights['y_mean']


def choose(raw,b,shift):
    v = (raw+shift).reshape(3,48,2,-1)
    if v.shape[-1]==3:
        v = v[...,:1]+v[...,1:]
    f,p = v[...,0,:],v[...,1,:]
    f = np.where(b[...,None],f,0.)
    return np.argmax(np.stack((np.zeros_like(p),f,p)),0),(f>0).astype(int)


def audit_line(root,s):
    data = read(root/f'line{s}.npz')
    model = read(root/f'model{s}.npz')
    train = read(root/f'train{s}.npz')
    cal = read(root/f'cal{s}.npz')
    old = Path(__file__).resolve().parents[1]/'B-depth-11-20261229'
    if not old.exists():
        old = old.parent/'depth11'
    source = old/'results'/f'train{s-1000}.npz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==model['old_digest']
    previous = read(source)
    hidden = data['x']
    fchange = data['free']>model['global_bias']
    assert np.all(fchange==(hidden[...,14]>0))
    assert np.all(data['free']>=model['global_bias'])
    for k,value in read(root/f'lock{s}.npz').items():
        np.testing.assert_array_equal(value,data[k])
    fingerprints = [fp for dataset in (train,cal,data) for name in ('past_digest','digest')
                    for fp in dataset[name].flat]
    assert len(set(fingerprints))==len(fingerprints)
    mode = set(map(tuple,train['profile'].reshape(-1,4)))
    known = np.array([tuple(v) in mode for v in data['profile'].reshape(-1,4)]).reshape(3,48)
    np.testing.assert_array_equal(~known,data['unseen'])
    for key,raw in [('split','raw'),('joint','direct')]:
        weights = {k[len(key)+1:]:v for k,v in model.items() if k.startswith(key+'_')}
        target = []
        for d in (train,cal):
            # Return under F and P minus return under G.
            cost = d['totals'][:,:,0,:,:,:3].sum(-1)
            difference = cost[:,:,0:1,:]-cost[:,:,1:,:]
            if key=='joint':
                difference = difference[...,1:]+difference[...,:1]
            target.append(difference.reshape(2*d['x'].shape[1],-1))
        np.testing.assert_allclose(target[0].mean(0),weights['y_mean'],atol=1e-10)
        np.testing.assert_allclose(target[0].std(0).clip(min=1e-10),weights['y_std'],atol=1e-10)
        calibrated = (target[1]-output(weights,cal['x'].reshape(-1,15))).mean(0)
        np.testing.assert_allclose(calibrated,weights['shift'],atol=2e-5,rtol=0.)
        np.testing.assert_allclose(data[raw],output(weights,hidden),atol=2e-5,rtol=0.)
    p,off = choose(data['raw'],fchange,model['split_shift'])
    cold,_ = choose(data['raw'],fchange,0.)
    joint,_ = choose(data['direct'],fchange,model['joint_shift'])
    old_decision = (output(previous,hidden[...,:14])>0)*2
    simple = np.zeros_like(p)
    simple[...,1] = (abs(hidden[...,2]-hidden[...,9])>=.10)*2
    np.testing.assert_array_equal(data['decision'],np.stack((p,off,cold,joint,old_decision,simple),-1))
    # Coverage within exactly equal free alternatives.
    outcomes = data['totals'][:2,...,:3].sum(-1).mean(2)
    rewards = -(outcomes[...,:1]+outcomes[...,1:])/np.array([256,4224])
    buy = p[:2]==2
    threshold = np.where(off[:2]==1,data['free'][:2,:,None],model['global_bias'])
    baseline = np.where(off[:2]==1,rewards[:,:,1,:],rewards[:,:,0,:])
    gain = rewards[:,:,2,:]-baseline
    perm = np.broadcast_to(buy.mean(1,keepdims=True),buy.shape)
    matched = np.zeros_like(gain)
    for w in range(2):
        for h in range(2):
            for v in np.unique(threshold[w,:,h]):
                mask = threshold[w,:,h]==v
                matched[w,mask,h] = buy[w,mask,h].mean()
    return dict(paid=buy,increment=gain,off=buy*gain,
                original=(buy-perm)*gain,fixed_threshold=(buy-matched)*gain,
                between_threshold=(matched-perm)*gain,movable=(matched>0)&(matched<1),
                fallback_free=off[:2]==1,unseen=np.repeat(data['unseen'][:2,:,None],2,axis=2),
                fallback_vs_G=baseline-rewards[:,:,0,:])


def count(a):
    return int(np.count_nonzero(a))


def main(root):
    rows = [audit_line(root,s) for s in range(52001,52014)]
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_allclose(data['original'],data['fixed_threshold']+data['between_threshold'],atol=1.e-14)
    summary = json.loads((root/'summary.json').read_text())
    m = summary['panels']['main']['all']
    for k,f in [('original','permuted'),('off','off')]:
        assert abs(data[k].mean()-m[f]['mean'])<1e-12
    paid,delta = data['paid'],data['increment']
    groups = dict(main=np.ones_like(paid),free=data['fallback_free'],global_b=~data['fallback_free'],
                  uncommon=data['unseen'])
    sub = {}
    for name,g in groups.items():
        sub[name] = dict(cases=count(g),paid=count(g&paid),positive=count(g&paid&(delta>0)),
                         negative=count(g&paid&(delta<0)),missed=count(g&~paid&(delta>0)),
                         movable=count(g&data['movable']),
                         off_contribution=float((data['off']*g).mean()))
    def ci(a):
        means = a.mean((1,2,3))
        m = means.mean()
        w = means.std(ddof=1)*2.178813/np.sqrt(13)
        return dict(mean=float(m),low=float(m-w),high=float(m+w),
                    positive_lines=count(means>0),all_lines=means.tolist())
    vals = {k:ci(data[k]) for k in ('original','fixed_threshold','between_threshold','off','fallback_vs_G')}
    print(json.dumps(dict(subsets=sub,estimates=vals),indent=2,allow_nan=False))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(Path(sys.argv[1]))

