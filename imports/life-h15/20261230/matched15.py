"""Prospective follow-up of Life-H15 after the matched-budget result."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import t as student
import life15 as h

NAMES = ('learn','memory','experience','grow','more_learn','more_memory','more_experience')
OLD = [0,1,2,3]
BUDGET = [4,5,6,3]


def simulate(identifier):
    group,j = identifier
    source,num,new = 156000+group,j,157000+group
    state = h.prev.training_start(source,num)
    p,lr = state['model'],state['lr']
    retained = [h.life.observed(source,num,t) for t in (1,10,11,12)]
    def archived(a):
        return h.d0.concat(*[h.d0.split(s,a,a+4) for s in retained])
    def rng(t,key):
        return h.life.stream(new,num,t,key)
    def world(t,key,n,law):
        return h.d0.world(rng(t,key),n,law)
    record = np.zeros((5,7,6,4))
    features,weights = [],[h.pack(p)]
    for m,seq in enumerate(h.SEQUENCES):
        history = [world(t+1,10,48,law) for t,law in enumerate(seq[:3])]
        x,parent = h.prepare(p,lr,history,archived(36))
        features.append(x)
        weights.append(h.pack(parent))
        arms = [deepcopy(parent) for _ in NAMES]
        arms[3] = parent.grow(3,rng(4,30),cap=15)
        np.testing.assert_allclose(arms[3].forward(history[-1][0])[0],
                                   parent.forward(history[-1][0])[0],rtol=0,atol=1.e-12)
        budget = h.tariff(arms[3].n)*6
        for t in range(4,10):
            base = h.d0.split(world(t,10,48,seq[-1]),0,24)
            sets = [h.d0.concat(base,q) for q in (h.d0.split(base,0,16),archived(0),
                                                  world(t,11,16,seq[-1]))]
            current = world(t,20,96,seq[-1])
            old = world(t,21,96,0)
            for k,model in enumerate(arms):
                kind = k%4
                charged = int(h.FEE[kind])
                steps = 6 if k<4 else (budget-charged)//h.tariff(model.n)
                for _ in range(steps):
                    charged += model.train(sets[kind%3],lr)
                assert steps>=6 and charged+h.RESERVE<=h.CAP
                if k>=4:
                    assert 0<=budget-charged<h.tariff(model.n)
                record[m,k,t-4] = model.loss(current),model.loss(old),charged,steps
        weights.extend(map(h.pack,arms))
    np.testing.assert_array_equal(features[1],features[4])
    return np.array([source,num,new]),np.stack(features),record,np.stack(weights)


def generate(out,phase,groups):
    jobs = [(g,j) for g in groups for j in range(24)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        ids,x,z,weights = map(np.stack,zip(*pool.map(simulate,jobs)))
    assert np.isfinite(z).all() and np.isfinite(weights).all()
    data = dict(seeds=ids,x=x,current=z[...,0],old=z[...,1],mac=z[...,2].astype(int),
                steps=z[...,3].astype(int))
    np.savez_compressed(out/(phase+'.npz'),**data)
    for i in range(0,len(ids),6):
        np.savez_compressed(out/f'{phase}_weights_{i:02}.npz',weights=weights[i:i+6])
    print(phase,len(jobs),flush=True)
    return data


def menu(d,actions,small=False):
    x = d['x'].copy()
    if small:
        x[...,2:] = 0.
    return dict(x=x,**{k:d[k][:,:,actions] for k in ('current','old','mac')})


def estimates(contrasts):
    table = {}
    for k,row in contrasts.items():
        v = row.mean(1)
        assert v.shape==(72,)
        se = v.std(ddof=1)/np.sqrt(72)
        err = student.ppf(.975,71)*se
        m = v.mean()
        p = float(2*student.sf(abs(m)/se,71)) if se else float(m==0)
        table[k] = dict(mean=m,low=m-err,high=m+err,p=p,series=v.reshape(3,24).mean(1).tolist())
    adj = 0.
    for j,row in enumerate(sorted(table.values(),key=lambda z:z['p'])):
        adj = max(adj,min(1.,row['p']*(3-j)))
        row.update(holm=adj,passed=bool(adj<=.05 and row['low']>0 and
                                      sum(v>0 for v in row['series'])>=2))
    return table


def summarize(test,choices,best):
    old,matched = [h.cost(menu(test,ix)) for ix in (OLD,BUDGET)]
    v = matched.mean(-1)
    net = choices['adjusted']
    arm = choices['original']
    ref = choices['restricted']
    payoff = h.take(v,net)
    contrasts = dict(original=h.take(v,arm)-payoff,restricted=h.take(v,ref)-payoff,
                     fixed=v[:,:,best]-payoff)
    tests = estimates(contrasts)
    old_error = test['old'][:,:,BUDGET,3:].mean(-1)
    a,b = [h.take(old_error,k).mean() for k in (net,ref)]
    label,prior = h.labels(matched),h.labels(old)
    def counts(mask,decision):
        return {key:dict(n=int((mask==value).sum()),growth=int(((mask==value)&(decision==3)).sum()))
                for key,value in [('benefit',1),('harm',-1),('uncertain',0)]}
    def report(selector):
        return dict(actions=np.bincount(selector.ravel(),minlength=4).tolist(),
                    loss=h.take(v,selector).mean(),counts=counts(label,selector))
    width = test['x'][:,0,0]
    by_width = {}
    for n in np.unique(width):
        use = width==n
        by_width[str(int(n))] = dict(lines=int(use.sum()),counts=counts(label[use],net[use]),
                                     gain_vs_original=contrasts['original'][use].mean(),
                                     gain_vs_restricted=contrasts['restricted'][use].mean())
    full = h.cost(test).mean(-1)
    optimal = v.argmin(-1)
    return dict(support=bool(all(q['passed'] for q in tests.values()) and a<=1.05*b),
                names=NAMES,matched_menu=BUDGET,retention=[a,b],tests=tests,
                constant=best,constant_losses=full.mean((0,1)).tolist(),
                original_menu=dict(loss=h.take(old.mean(-1),arm).mean(),counts=counts(prior,arm)),
                policies={k:report(u) for k,u in choices.items()},by_width=by_width,
                different_best=int((optimal[:,1]!=optimal[:,4]).sum()),
                opposite=int((label[:,1]*label[:,4]<0).sum()))


def run(out):
    out.mkdir(exist_ok=False)
    train = generate(out,'train',range(1,5))
    models = {k:h.fit(menu(train,ix,k=='width')) for k,ix in
              [('original',OLD),('adjusted',BUDGET),('width',BUDGET)]}
    best = int(h.cost(menu(train,BUDGET)).mean((0,1,3)).argmin())
    np.savez_compressed(out/'fit.npz',best=best,**{k+'_'+key:z for k,m in models.items() for key,z in m.items()})
    test = generate(out,'test',range(101,104))
    scores,choices = {},{}
    for k,m in models.items():
        x = test['x'].copy()
        if k=='width':
            x[...,2:] = 0.
        scores[k] = h.predict(m,x)
        choices[k] = scores[k].mean(0).argmax(-1)
        np.testing.assert_array_equal(choices[k][:,1],choices[k][:,4])
    choices['restricted'] = scores['adjusted'].mean(0)[...,:3].argmax(-1)
    np.savez_compressed(out/'decisions.npz',**choices,**{k+'_scores':v for k,v in scores.items()})
    result = summarize(test,choices,best)
    h.write_json(out/'summary.json',result)
    print('support',result['support'])


if __name__=='__main__':
    if len(sys.argv)!=2 or not __debug__:
        raise SystemExit('python3 -B matched15.py NEW_DIRECTORY')
    run(Path(sys.argv[1]))
