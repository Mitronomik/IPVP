"""Check the frozen panel, access boundaries, coupling and simulator."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from run45 import ROOT, COHORT, read, N, M, PRICE, FEE, agent, restore, simulate, same

assert len(set(row['seed'] for row in COHORT)) == 24
for row in COHORT:
    seed = int(row['seed'])
    h, d = read(ROOT/f'artifacts/origin_{seed}.zip')
    assert h['row'] == row and h['blocks'] == M
    assert all(np.isfinite(v).all() for v in d.values())
    nets = restore(d)
    sim = simulate(seed, nets)
    same(sim, {k:d[k] for k in sim})
    assert (d['hits'][:N] == 0).all() and (d['hits'] <= 16).all()
    assert (d['mix_hits'][d['mix_m']==192] == 0).all()
    for i, m in enumerate(M):
        hit = d['hits'][i*N:(i+1)*N]
        assert abs(hit.mean()/16 - (192//m-1)/191) < .02
    for name in ['groups', 'g16', 'g32', 'mix_groups']:
        g = d[name]
        assert (g.sum(1)==144).all() and g.min() >= 0 and g.max() <= 48
        if name != 'mix_groups':
            assert np.array_equal(g, np.tile(g[:N], (len(g)//N, 1)))
            assert np.all(48-g[:,0] == {'groups':24, 'g16':16, 'g32':32}[name])
    for name in ['cheap','expensive','futile','no','forced','swap','edge16','edge32']:
        a = d[name]
        assert np.array_equal(a[:N,[0,1,3,4]], a[N:2*N,[0,1,3,4]])
        ask = a[:,1].astype(bool)
        hits = d['hits'][:len(a)]
        if name == 'swap':
            hits = np.roll(hits,N)
        assert np.array_equal(a[:,2], np.where(ask, hits, -1))
        assert np.array_equal(a[~ask,3:5], a[~ask,5:7])
        assert np.array_equal(a[:,7], a[:,5] > (.075 if name=='futile' else PRICE))
    assert np.array_equal(d['swap'][:,5:], np.roll(d['cheap'][:2*N,5:], N, axis=0))
    def reject(ix):
        raise AssertionError('read before authorization')
    g = d['groups'][:2*N]
    assert np.array_equal(agent.act(nets, g, PRICE, FEE, reject, 'never'), d['no'])
    calls = []
    def reveal(ix):
        calls.append(ix.copy())
        return d['hits'][:2*N][ix]
    a = agent.act(nets, g, PRICE, FEE, reveal)
    assert np.array_equal(a, d['cheap'][:2*N])
    assert len(calls) == int(a[:,1].any())
    if calls:
        assert np.array_equal(calls[0], a[:,1])
    print(seed, 'OK')
print('24 panels OK: frozen replay, twin equality, receipt access, exchange, layouts, collision rates')
