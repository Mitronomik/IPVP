"""Remove boost, then remove the region j=22..26 altogether."""
from run45 import (ROOT, COHORT, STEPS, BATCH, PRICE, agent, ordinary, continuation,
                   simulate, Adam, save, read, same, ProcessPoolExecutor)
import sys
import hashlib
import numpy as np

PANEL = [r for r in COHORT if (r['group'],r['origin']) == ('main','16')]
MODES = ('natural','gap')


def train(seed, mode):
    rng = np.random.default_rng([seed,452])
    nets = [agent.initialize(rng, 6, 2), agent.initialize(rng, 5, 1)]
    data = {}
    for phase, name in enumerate(['value','check']):
        opt, curve = Adam(), []
        hist = np.zeros(49, dtype='int64')
        for t in range(STEPS):
            m, groups = ordinary(rng, BATCH)
            if mode == 'gap':
                bad = abs(groups[:,0]-24) <= 2
                while bad.any():
                    m[bad], groups[bad] = ordinary(rng, int(bad.sum()))
                    bad = abs(groups[:,0]-24) <= 2
            hist += np.bincount(48-groups[:,0], minlength=49)
            d = continuation(rng, m)
            price = rng.choice([PRICE, .075], BATCH)
            lr = .0035*(1-.96*t/STEPS)
            curve.append(agent.train_batch(nets, opt, phase, groups, d['hits'], price,
                                           d['extra'], d['final'], lr))
        data[name+'_loss'] = np.asarray(curve,'float32')
        data[name+'_hist'] = hist
        assert hist.sum() == STEPS*BATCH
        assert (hist[22:27].sum()==0) == (mode=='gap')
        data.update({name+'_'+k:v for k,v in nets[phase].items()})
    return nets, data


def job(args):
    row, mode, action = args
    seed = int(row['seed'])
    base = ROOT/f'artifacts/origin_{seed}.zip'
    meta, tape = read(base)
    nets, data = train(seed, mode)
    sim = simulate(seed, nets)
    # Store immutable input tapes once, in the primary archive.
    actions = [k for k,v in sim.items() if v.ndim==2 and v.shape[1]==8]
    fixed = {k:v for k,v in sim.items() if k not in actions}
    same(fixed, {k:tape[k] for k in fixed})
    assert len(actions) == 11
    data.update({k:sim[k] for k in actions})
    meta.update(mode=mode, base_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
    path = ROOT/f'artifacts/{mode}_{seed}.zip'
    if action == 'fit':
        save(path,meta,data)
    h, d = read(path)
    assert h == meta
    same(data,d)
    return f'{seed} {mode} {action} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__ == '__main__':
    action = sys.argv[1]
    assert action in ('fit','replay') and len(PANEL)==13
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job, [(row,m,action) for row in PANEL for m in MODES]):
            print(report, flush=True)
