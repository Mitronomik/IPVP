"""Acquisition, training and exact replay. Hidden variables stay in the simulator."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import hashlib
import sys
import numpy as np
import agent45 as agent

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/'B-20261229-43/src'))
from run43 import Adam, save, read, same

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
STEPS, BATCH, N = 4000, 256, 1024
M = [192, 4, 8, 16, 32, 64, 96]
PRICE, FEE = .025, .002
FIELDS = ['check_value','ask','receipt','gross0','risk0','gross1','risk1','buy']


def layout(rng, j):
    # Remaining errors are sampled without replacement across 3 x 48 places.
    left = 48-j
    a = rng.hypergeometric(left, 144-left, 48)
    b = rng.hypergeometric(left-a, 96-left+a, 48)
    return (48-np.column_stack([j, a, b, left-a-b])).astype('int8')


def ordinary(rng, n, boost=False):
    m = rng.choice([192, 4], n)
    j = rng.binomial(48, np.where(m == 4, .6, .4))
    if boost:
        j[rng.random(n) < .25] = 24
    return m, layout(rng, j)


def continuation(rng, m):
    p = rng.beta(3+.75*m, 1+.25*m)
    # Index records before any display permutation. Pair sampling is uniform
    # and independent of display order. Integer quotient is the parent ID.
    a = rng.integers(192, size=(len(m), 16))
    b = (a+rng.integers(1, 192, size=a.shape)) % 192
    copies = (192//m)[:, None]
    hits = (a//copies == b//copies).sum(1).astype('int8')
    extra = rng.binomial(24, p).astype('int8')
    final = rng.binomial(32, p[:, None], size=(len(m), 2)).astype('int8')
    return dict(p=p, hits=hits, extra=extra, final=final)


def train(seed):
    rng = np.random.default_rng([seed, 450])
    nets = [agent.initialize(rng, 6, 2), agent.initialize(rng, 5, 1)]
    data = {}
    for phase, name in enumerate(['value', 'check']):
        opt, curve = Adam(), []
        for t in range(STEPS):
            m, groups = ordinary(rng, BATCH, True)
            d = continuation(rng, m)
            price = rng.choice([PRICE, .075], BATCH)
            lr = .0035*(1-.96*t/STEPS)
            curve.append(agent.train_batch(nets, opt, phase, groups, d['hits'], price,
                                           d['extra'], d['final'], lr))
        data[name+'_loss'] = np.asarray(curve, 'float32')
        data.update({name+'_'+k:v for k,v in nets[phase].items()})
    return nets, data


def restore(d):
    return [{k:d[tag+'_'+k] for k in 'ubvdwe'} for tag in ('value', 'check')]


def simulate(seed, nets):
    rng = np.random.default_rng([seed, 451])
    m = np.repeat(M, N)
    d = continuation(rng, m)
    g = np.tile(layout(rng, np.full(N, 24)), (len(M), 1))
    hits = d['hits']
    d['groups'] = g
    d['cheap'] = agent.act(nets, g, PRICE, FEE, lambda ix:hits[ix])
    both = slice(0, 2*N)
    twin = hits[both]
    for name, price, fee, mode in [('no', PRICE, FEE, 'never'),
                                   ('forced', PRICE, FEE, 'always'),
                                   ('swap', PRICE, FEE, 'free'),
                                   ('expensive', PRICE, .035, 'free'),
                                   ('futile', .075, FEE, 'free')]:
        signal = np.roll(twin, N) if name == 'swap' else twin
        d[name] = agent.act(nets, g[both], price, fee, lambda ix:signal[ix], mode)
    for j in (16, 32):
        edge = np.tile(layout(rng, np.full(N, j)), (2, 1))
        d[f'g{j}'] = edge
        d[f'edge{j}'] = agent.act(nets, edge, PRICE, FEE, lambda ix:twin[ix])
    m0, g0 = ordinary(rng, 4*N)
    tape = continuation(rng, m0)
    d.update({'mix_'+k:v for k,v in tape.items()}, mix_groups=g0, mix_m=m0.astype('int16'))
    for mode in ('free', 'never', 'always'):
        d['mix_'+mode] = agent.act(nets, g0, PRICE, FEE, lambda ix:tape['hits'][ix], mode)
    return d


def job(args):
    row, mode = args
    seed = int(row['seed'])
    path = ROOT/f'artifacts/origin_{seed}.zip'
    meta = dict(row=row, n=N, blocks=M, fields=FIELDS, steps=STEPS, batch=BATCH)
    nets, weights = train(seed)
    data = dict(**weights, **simulate(seed, nets))
    if mode == 'fit':
        save(path, meta, data)
    h, d = read(path)
    assert h == meta
    same(data, d)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__ == '__main__':
    mode = sys.argv[1]
    assert mode in ('fit', 'replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job, [(row,mode) for row in COHORT]):
            print(report, flush=True)
