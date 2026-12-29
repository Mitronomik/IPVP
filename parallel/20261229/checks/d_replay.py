"""Descriptive post-hoc replay of D-open-20C. No retraining or files in the source tree."""
import sys, csv, hashlib, json, os
from pathlib import Path
import numpy as np
from itertools import islice

d = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2])
out.mkdir(exist_ok=True, parents=True)
if not __debug__:
    raise RuntimeError("Run without -O")
sys.path.insert(0,str(d))
files = json.loads(Path(__file__).with_name('d_inputs.json').read_text())
for name,digest in files.items():
    assert hashlib.sha256((d/name).read_bytes()).hexdigest()==digest,name
from complement20 import context, pick, Window
from world20 import TRAIN, SEEDS, KINDS, book, stream

def q(a,bits,axis=None):
    k = (1 << (bits-1))-1
    scale = np.max(np.abs(a),axis=axis,keepdims=True) / k
    scale = np.where(scale > 0, scale, 1)
    return np.clip(np.rint(a / scale),-k,k) * scale

def score(w,ids,x,target,truth):
    g,_,_,cost = w.search(ids)
    def mse(model):
        return float(np.mean((model.predict(x[64:])-target)**2))
    err = mse(g)
    both = bool(truth) and all(t in [w.words[j] for j in ids] for t,_ in truth)
    correct = bool(truth) and set(g.keys)==set(truth)
    best = min([mse(w.fit(()))]+[mse(w.fit(((j,k),))) for j in ids for k in range(4)])
    strict = len(truth)==2 and correct and best - err >= 0.02
    return (err,int(both),int(correct),int(strict),best,len(g.weights),cost)

def replay():
    for seed in SEEDS:
        with np.load(d / 'complement' / f'extra{seed}.npz',allow_pickle=False) as f:
            a = {k:f[k] for k in ('hidden','checkpoints','metrics','ids','kind')}
        for b in range(10):
            words = book(seed,b)
            h, v = a['hidden'][b], a['checkpoints'][b,-1,0]
            assert h.shape == (15,32) and v.shape == (32,)
            seq = stream(seed+500+b,words)
            for t,(kind,truth,x,y,target) in enumerate(islice(seq,TRAIN,None)):
                assert kind == a['kind'][b,t]
                w = Window(words,x[:48],y[:48])
                first, feat = context(w)
                def choose(H,V):
                    return pick(first,feat[:,1]**2+np.tanh(feat@H)@V)
                base = choose(h,v)
                fixed = pick(first,feat[:,3])
                # Allocate one slot to each policy. Avoid repeats. No labels or new data.
                hybrid = [first, base[1], next(j for j in fixed[1:] if j != base[1])]
                routes = dict(learned=base,residual=fixed,split=hybrid)
                for bits in (8,4):
                    routes[f'w{bits}'] = choose(q(h,bits,axis=0),q(v,bits))
                cache={}
                for name,ids in routes.items():
                    key = tuple(ids)
                    if key not in cache:
                        cache[key] = score(w,ids,x,target,truth)
                    r = cache[key]
                    if name in ('learned','residual'):
                        j = 0 if name=='learned' else 3
                        np.testing.assert_array_equal(ids,a['ids'][b,t,j])
                        np.testing.assert_allclose(r,a['metrics'][b,t,j],rtol=0,atol=1e-10)
                    yield dict(seed=seed,life=b,task=t+TRAIN+1,kind=KINDS[kind],rule=name,
                               ids=' '.join(map(str,ids)),changed=int(set(ids)!=set(base)),
                               mse=r[0],both=r[1],correct=r[2],strict=r[3],best=r[4],width=r[5],cost=r[6])

def reduce_rows(rows):
    return dict(n=len(rows),mse=float(np.mean([r['mse'] for r in rows])),
                strict=sum(r['strict'] for r in rows),both=sum(r['both'] for r in rows),
                changed=sum(r['changed'] for r in rows),mean_search_cost=float(np.mean([r['cost'] for r in rows])))

def summary(rows):
    return {key:{rule:reduce_rows([r for r in rows if r['rule']==rule and r['kind'] in kinds])
                 for rule in ('learned','residual','split','w8','w4')}
            for key,kinds in [('single_pair',('single','pair')),('all',KINDS)]+[(k,(k,)) for k in KINDS]}

if __name__ == '__main__':
    data = list(replay())
    assert len(data)==5*2160
    with (out/'d_replay.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    result = {'pooled':summary(data)}
    for seed in SEEDS:
        result[str(seed)] = summary([r for r in data if r['seed']==seed])
    (out/'d_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result['pooled']['pair'],indent=2))

