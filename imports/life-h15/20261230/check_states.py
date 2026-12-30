"""Verify every test snapshot, gradient transition, charge and exam in Life-H15.

Only the original D0 environment, gradient step and new-tensor initializer
are reused. No Life, Life 0.2 or Life-H14/H15 simulator is imported.
"""
from pathlib import Path
import copy
import hashlib
import json
import sys
import numpy as np


HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1] / 'life-02' / '20261229'
if not OLD.is_dir():
    OLD = HERE.parents[1] / 'Life02'
PIN = '8ebc12d0196c783dfa86caf1194b147782cbd18ea99f33f134b07b2019b1f55e'
ENGINE = 'D-open/development/D-20261228-01/d0.py'
CONTEXTS = ('0000', '1111', '1100', '0011', '1110')
FIELDS = ('current', 'old', 'mac', 'steps', 'width')


def load_engine():
    manifest = OLD/'SHA256SUMS'
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == PIN
    names = set()
    for entry in manifest.read_text().splitlines():
        digest, name = entry.split('  ', 1)
        assert name not in names and hashlib.sha256((OLD/name).read_bytes()).hexdigest() == digest
        names.add(name)
    assert ENGINE in names
    assert {f'raw/{2026122902+i}-{j:02d}.npz' for i in range(3) for j in range(16)} <= names
    sys.path.insert(0, str((OLD/ENGINE).parent))
    import d0
    assert Path(d0.__file__).resolve() == (OLD/ENGINE).resolve()
    print('Life 0.2 checksums verified:', len(names), flush=True)
    return d0


def load(path):
    with np.load(path,allow_pickle=False) as z:
        data = {k:z[k] for k in z.files}
    assert all(np.isfinite(v).all() for v in data.values())
    return data


def close(x,y):
    a,b = np.asarray(x),np.asarray(y)
    assert a.shape == b.shape
    deviation = float(np.max(np.abs(a-b)))
    assert deviation <= 1.e-12, deviation
    return deviation


def unpack(v, n):
    assert n in (3,6,9,12,15)
    end = n*n + 7*n + 2
    assert v.ndim == 1 and len(v) >= end and not v[end:].any()
    a,b,c,bias,offset = np.split(v[:end], np.cumsum([4*n,n*n,2*n,n]))
    return (a.reshape(n,4),b.reshape(n,n),c.reshape(2,n),bias,offset)


def flat(model):
    v = np.concatenate([w.ravel() for w in model.arrays()])
    return np.pad(v,(0,332-len(v)))


def original(d0, seed, line):
    f = load(OLD / 'raw' / f'{seed}-{line:02}.npz')
    doc = json.loads(f['journal'].tobytes())
    assert (doc['seed'], doc['line']) == (seed,line)
    k = doc['modes'].index('v02') + 12*len(doc['modes'])
    widths = f['widths'].ravel().astype(int)
    offsets = np.cumsum(np.r_[0,widths*(widths+7)+2])
    n = widths[k]
    weights = unpack(f['weights'][offsets[k]:offsets[k+1]], n)
    event = doc['events'][11]
    assert event['g']==12 and event['history']==[1,9,10,11]
    return d0.RNN(*(a.copy() for a in weights)), event['events']['v02']['lr']


def forward(weights,x):
    # Column recurrence and explicit per-frame outputs.
    a,b,c,bias,offset = weights
    h = np.zeros((len(bias),len(x)))
    ys = np.empty((len(x),x.shape[1],2))
    hits = 0
    for t,frame in enumerate(x.swapaxes(0,1)):
        h = np.tanh(a @ frame.T + b @ h + bias[:,None])
        hits += int(np.count_nonzero(np.abs(h)>.8))
        ys[:,t] = (c @ h).T + offset
    return ys, hits/(h.size*x.shape[1])


def assess(model,block):
    y,rate = forward(model.arrays(),block[0])
    return np.mean(np.square(block[1]-y)),rate


def expand(d0,base,random):
    n = base.n
    candidate = d0.RNN.new(n+3,random)
    candidate.A[:n] = base.A
    candidate.B[:n,:] = 0.
    candidate.B[:n,:n] = base.B
    candidate.C[:,:n] = base.C
    candidate.C[:,n:] = 0.
    candidate.b[:n] = base.b
    candidate.c[:] = base.c
    return candidate


def subset(pair,sl):
    return tuple(v[sl] for v in pair)


def cat(*items):
    return tuple(np.concatenate(a, axis=0) for a in zip(*items,strict=True))


def audit(root):
    if not __debug__:
        raise RuntimeError('Assertions required')
    root = Path(root)
    d0 = load_engine()
    data = load(root/'test.npz')
    assert data['x'].shape==(48,5,14)
    for k in FIELDS:
        assert data[k].shape==(48,5,4,6) and data['extra_'+k].shape==(48,5,3,6)
    full = {k:np.concatenate((data[k],data['extra_'+k]),axis=2) for k in FIELDS}
    max_gap = dict(prefix=0., weights=0., exam=0., growth=0.)
    checked, updates = 0,0
    for i in range(48):
        line = i%16
        source,seed = 2026122902+i//16,154101+i//16
        np.testing.assert_array_equal(data['seeds'][i],(source,line,seed))
        saved = load(root/f'test_{i:02}.npz')
        assert saved['snapshots'].shape==(5,332) and saved['weights'].shape==(5,7,6,332)
        parent,lr = original(d0,source,line)
        np.testing.assert_array_equal(flat(parent),saved['source_weights'])
        np.testing.assert_array_equal(saved['snapshots'][1],saved['snapshots'][4])
        np.testing.assert_array_equal(data['x'][i,1],data['x'][i,4])
        def rng(g,k,origin=seed):
            return np.random.default_rng([origin,line,g,k])
        archive = [d0.world(rng(g,10,source),48,0) for g in (1,10,11,12)]
        memory = cat(*(subset(a,slice(4)) for a in archive))
        reserve = cat(*(subset(a,slice(36,40)) for a in archive))
        for c,context in enumerate(CONTEXTS):
            base = copy.deepcopy(parent)
            features = [base.n,lr]
            for g,law in enumerate(context[:3],1):
                obs = d0.world(rng(g,10),48,int(law))
                val = subset(obs,slice(24,36))
                pre = assess(base,val)[0]
                for _ in range(2):
                    base.train(subset(obs,slice(24)),lr)
                post,saturation = assess(base,val)
                features.extend([pre,post,assess(base,reserve)[0],saturation])
            max_gap['prefix'] = max(max_gap['prefix'],close(data['x'][i,c],features))
            np.testing.assert_array_equal(flat(base),saved['snapshots'][c])
            models = [copy.deepcopy(base) for _ in range(7)]
            models[3] = expand(d0,base,rng(4,30))
            old_pred = forward(base.arrays(),reserve[0])[0]
            grown = forward(models[3].arrays(),reserve[0])[0]
            gap = close(old_pred,grown)
            close(gap,data['invariance'][i,c])
            max_gap['growth'] = max(max_gap['growth'],gap)
            for t in range(6):
                g = t+4
                law = int(context[-1])
                main = subset(d0.world(rng(g,10),48,law),slice(24))
                experience = d0.world(rng(g,11),16,law)
                regular = cat(main,subset(main,slice(16)))
                batches = [regular,cat(main,memory),cat(main,experience)]
                panels = cat(d0.world(rng(g,20),96,law),d0.world(rng(g,21),96,0))
                max_steps = 6*1200*models[3].n*(models[3].n+6)
                for j,model in enumerate(models):
                    arm = (0,1,2,0,0,1,2)[j]
                    cost = (0,10_000,160_000)[arm]
                    unit = 1200*model.n*(model.n+6)
                    steps = 6 if j<4 else (max_steps-cost)//unit
                    work = steps*unit+cost
                    assert steps>=6 and work+10_000*(t==0)<=3_400_000
                    if j>=4:
                        assert work<=max_steps<work+unit
                    ix = (i,c,j,t)
                    assert full['mac'][ix]==work and full['steps'][ix]==steps
                    assert full['width'][ix]==parent.n+3*(j==3)
                    for _ in range(steps):
                        assert model.train(batches[arm],lr)==unit
                    updates += steps
                    state = saved['weights'][c,j,t]
                    max_gap['weights'] = max(max_gap['weights'],close(flat(model),state))
                    y = forward(unpack(state,model.n),panels[0])[0]
                    loss = np.square(y-panels[1]).reshape(2,-1).mean(1)
                    max_gap['exam'] = max(max_gap['exam'],close(loss,[full[k][ix] for k in ('current','old')]))
                    checked += 1
        if not (i+1)%16:
            print('series',i//16,'16 lines verified',flush=True)
    assert checked==10080
    print('48 archived starts and 240 prefixes, all features and growth invariance verified')
    print(checked,'transitions with',updates,'updates and',checked*2,'MSE values verified')
    print('Max absolute discrepancy:',max_gap)
    print('PASS')
    return True


if __name__=='__main__':
    audit(sys.argv[1])
