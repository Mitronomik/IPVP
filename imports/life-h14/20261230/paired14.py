"""Paired diagnostic after Life-H14. Keep the network at the fork unchanged."""
from pathlib import Path
import sys
import json
import copy
import numpy as np
from scipy.stats import t as student
import life14 as h

ROOT = Path(__file__).resolve().parent
NAMES = ('error','mac','available','ask','admit','accepted','gain','end','forecast','old')
C = {k:i for i,k in enumerate(NAMES)}


def model(w,n):
    shapes = [(n,4),(n,n),(2,n),(n,),(2,)]
    total = sum(np.prod(s) for s in shapes)
    assert np.all(w[total:]==0)
    parts = np.split(w[:total],np.cumsum([np.prod(s) for s in shapes[:-1]]))
    return h.d0.RNN(*(a.reshape(s).copy() for a,s in zip(parts,shapes)))


def fork(a):
    source,seed,line = map(int,a['ids'])
    k = int(a['k'])
    row = a['records'][0,0,:k]
    r = h.IDX
    after = row[-3:,r['post']]
    state = dict(model=model(a['weights'][0,0,k],int(row[-1,r['end']])),
                 lr=row[-1,r['lr']],last=after[-1],
                 slow=((after>.01)&(after>.9*row[-3:,r['pre']])).tolist())
    past = [h.life.observed(source,line,1)]
    past += [h.d0.world(h.life.stream(seed,line,j,10),48,0) for j in range(k-2,k+1)]
    return state,past


def segment(a,net,seed,sw,mode):
    state,hist = fork(a)
    k,line = int(a['k']),int(a['ids'][2])
    rows = []
    for t in range(k+1,21):
        obs = h.d0.world(h.life.stream(seed,line,t,10),48,sw)
        ev,_,p,c = h.grow_step(mode,state,*h.data(obs,hist),h.life.stream(seed,line,t,30),net)
        exam = h.d0.world(h.life.stream(seed,line,t,20+sw),64,sw)
        old = h.d0.world(h.life.stream(seed,line,t,20),64,0)
        chosen = state['model']
        gain = p.loss(exam)-c.loss(exam)-ev['extra']*h.RATE
        rows.append([chosen.loss(exam),ev['mac'],ev['available'],ev['ask'],ev['admit'],
                     ev['accepted'],gain,chosen.n,ev['estimate'],chosen.loss(old)])
        hist = [hist[0],*hist[-2:],obs]
    return np.array(rows)


def interval(values):
    x = np.asarray(values)
    assert x.shape==(48,)
    mean = x.mean()
    w = student.ppf(.975,47)*x.std(ddof=1)/np.sqrt(48)
    return dict(mean=mean,low=mean-w,high=mean+w,positive=int((x>0).sum()))


def loss(a,rate=1.):
    return (a[...,C['error']]+a[...,C['mac']]*rate*h.RATE).mean(-1)


def compute(out):
    out.mkdir(exist_ok=False)
    base = ROOT/'results'
    with np.load(base/'controller.npz',allow_pickle=False) as data:
        net = dict(data)
    original,additional,history = [],[],[]
    for i in range(3):
        packed = {}
        for j in range(16):
            with np.load(base/f'fork_{i}_{j:02}.npz',allow_pickle=False) as z:
                a = dict(z)
            k,s = int(a['k']),int(a['ids'][1])
            r = h.IDX
            old = a['records'][1,0,:k]
            prior = old[-2:]
            history.append(bool(np.all((prior[:,r['available']]==1)&(prior[:,r['ask']]==0)&
                       (prior[:,r['parent_error']]-prior[:,r['trial_error']]<prior[:,r['extra']]*h.RATE))))
            pair = np.stack([segment(a,net,s,1,mode) for mode in ('net','hold')])
            ref = a['records'][1,:,k:]
            np.testing.assert_array_equal(pair[0,:,C['error']],ref[0,:,r['mse1']])
            np.testing.assert_array_equal(pair[0,:,C['mac']],ref[0,:,r['mac']])
            full = (ref[1,:,r['mse1']]+ref[1,:,r['mac']]*h.RATE).mean()
            real,closed = loss(pair)
            original.append([full-real,full-closed,closed-real])
            fresh = np.array([[[segment(a,net,b+i,sw,m) for m in h.MODES[:4]]
                             for sw in (0,1)] for b in (2026123041,2026123051)])
            packed[f'original{j}'] = pair
            packed[f'extra{j}'] = fresh
            additional.append(fresh)
        np.savez_compressed(out/f'paired{i}.npz',**packed)
        print(i,flush=True)
    total,early,late = np.array(original).T
    np.testing.assert_allclose(early+late,total,rtol=0,atol=1.e-14)
    stats = dict(original=dict(total=interval(total),early=interval(early),late=interval(late)),
                 columns=NAMES,history=int(sum(history)))
    for sw,key in enumerate(('stable','switch')):
        rows = [z[:,sw] for z in additional]
        metrics = {}
        for price in (0,1,2):
            mean = np.stack([loss(z,price).mean(0) for z in rows])
            metrics[str(price)] = {name:interval(mean[:,idx]-mean[:,0]) for idx,name in enumerate(h.MODES[1:4],1)}
        first = np.stack([z[:,0,:4] for z in rows])
        favourable = (first[...,C['gain']]>0)&(first[...,C['available']]==1)
        opened = first[...,C['ask']]==1
        acted = first[...,C['accepted']]==1
        prior = np.array(history)[:,None]
        stats[key] = dict(prices=metrics,eligible_lines=int(first[:,0,0,C['available']].sum()),
            opportunities=int(favourable.any(-1).sum()),possible=int((prior&favourable.any(-1)).sum()),
            searched=int(opened.any(-1).sum()),accepted=int(acted.any(-1).sum()),
            successful=int((prior&(opened&favourable).any(-1)).sum()))
    (out/'summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:
        raise SystemExit('python3 -B paired14.py NEW_DIRECTORY')
    compute(Path(sys.argv[1]))
