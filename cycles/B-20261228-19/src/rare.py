"""19R. One alternative training distribution. 19X is a matched test-only control."""
import sys, hashlib
import numpy as np
from experiment import (POOL, ROOT, path, read, save, same, gate, direct, active,
                        D, TRACES, POP)

def practice(rng):
    p = rng.uniform(.06,.20,TRACES)
    high = rng.random(TRACES)<.5
    noise_left = np.zeros(TRACES,int)
    rows = []
    for t in range(128):
        if t:
            high ^= rng.random(TRACES)<.005
        noise_left = np.where(rng.random(TRACES)<.025, rng.integers(1,3,TRACES), noise_left)
        rows.append((rng.random(TRACES)<p) ^ high ^ (noise_left>0))
        noise_left -= 1
    return np.array(rows)

def train(seed, start):
    rng = np.random.default_rng(seed+7)
    centre = start.copy()
    sigma = np.full(D,.85)
    history, inputs, losses, draws = [centre.copy()], [], [], []
    for _ in range(64):
        w = rng.normal(centre,sigma,(POP,D))
        w[0] = centre
        data = practice(rng)
        s = np.zeros((POP,TRACES))
        n = s.copy()
        f = s+.5
        loss = s.copy()
        for x in data.astype(float):
            loss += (x - (s+.5)/(n+1))**2
            g = gate(w,s,n,f,x)
            s, n, f = g*s+x, g*n+1, .65*f+.35*x
        loss = loss.mean(1)/len(data)
        elite = w[loss.argsort(kind='stable')[:9]]
        centre = .25*centre+.75*elite.mean(0)
        sigma = np.maximum(.045,.35*sigma+.65*elite.std(axis=0))
        history.append(centre.copy())
        draws.append(w)
        losses.append(loss)
        inputs.append(data)
    return dict(centres=np.array(history), candidates=np.array(draws), train_x=np.array(inputs),
                train_mse=np.array(losses), weights=centre)


def run(i, mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    meta, prev = read(path(i))
    file = ROOT / f"artifacts/rare_{meta['seed']}.zip"
    if mode=='fit':
        assert not file.exists()
    seed = meta['seed']+40000000
    meta.update(training=seed+7,testing=seed+11,transfer=seed+17,
                primary_sha256=hashlib.sha256(path(i).read_bytes()).hexdigest(),
                series='19R', paired='19X')
    a = train(seed,prev['centres'][0])
    a.update(direct(seed,a))
    a.update(active(seed,a['weights'],prev['policy']))
    control = direct(seed,prev)
    control.update(active(seed,prev['weights'],prev['policy']))
    for name,value in control.items():
        if name in ('pre','reports','truth','events','journal','rank','policy'):
            assert np.array_equal(a[name],value)
        elif name in ('side','mse'):
            assert np.array_equal(a[name][1:],value[1:])
            a['x_'+name] = value[:1]
        else:
            a['x_'+name] = value
    if mode=='fit':
        save(file,meta,a)
    m,y = read(file)
    assert m==meta
    same(a,y)
    print(i,meta['seed'],mode,'OK',meta['primary_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
