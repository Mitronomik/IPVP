"""Access checks, counterfactual receipts, old classifier and DP validation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run48 import COHORT,ROOT,MODES,restore,previous,simulate,read,same,ag,N,H
from reference48 import grid,payoff,forward,optimum,lottery,prob,G

assert len(set(row['seed'] for row in COHORT))==24
for row in COHORT:
    seed = int(row['seed'])
    h,d = read(ROOT/f'artifacts/resume_{seed}.zip')
    table,sha = previous(seed)
    assert h['row']==row and h['base']==sha and all(np.isfinite(v).all() for v in d.values())
    assert d['delivery'].tolist()==[[0,128],[128,128],[0,0]]
    net = restore(d)
    sim = simulate(seed,net,table)
    same(sim,{k:d[k] for k in sim})
    assert np.array_equal(table[2,d['probe']],d['buy'])
    assert np.array_equal(d['trace'][0,:,0]%2,d['trace'][3,:,0]%2)
    for k,mode in enumerate(MODES):
        a = d['trace'][k]
        rates = dict(free=(1.,1.),blind=(0.,0.),half=(0.,.5)).get(mode,(0.,1.))
        receipt = a.astype(int)//2-1
        used = (a%2)==1
        visible = dict(free=np.ones_like(used),blind=np.zeros_like(used),
                       denied=np.zeros_like(used),half=used & d['eligible']).get(mode,used)
        assert np.array_equal(receipt,np.where(visible,d['state'],-1))
        # Replay reads only the stored receipt, after checking the chosen action.
        def request(t,act):
            assert np.array_equal(act,used[:,t])
            return receipt[:,t]
        b = ag.play(net,N,rates,request,mode=='frozen')
        assert np.array_equal(a,b)
        assert np.array_equal(used[:,0],np.full(N,grid(net,rates)[0,0,0]))
    g = payoff(table)
    assert np.max(g[0]+(g[1]-g[0])*prob(0,np.arange(1,H+1)))<0
    for speed,rates in [(1,(0.,1.)),(.5,(0.,1.)),(2,(0.,1.)),(1,(0.,.5)),(1,(1.,1.)),(1,(0.,0.))]:
        opt,pi = optimum(g,speed,rates)
        assert abs(forward(pi,g,speed,rates)[0]-opt)<1.e-10
        assert forward(grid(net,rates),g,speed,rates)[0]<=opt+1.e-10
    p = np.ones((H,2,H))
    p[:,0] = 1/16
    np.testing.assert_allclose(forward(p,g),lottery(1/16,g),rtol=0,atol=1.e-10)
    print(seed,'OK',len(d),'arrays',flush=True)
print('24 OK: B47 parent hashes, paired tape, masked replay, negative immediate value, exact references and probability conservation')
