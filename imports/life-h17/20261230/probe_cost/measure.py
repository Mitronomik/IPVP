"""H17-P. Check deployed transitions and match trial updates approximately by MAC."""
from pathlib import Path
import sys
import numpy as np
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import life17 as h
from runtime import PaidTrial,advance


def trial(w):
    return PaidTrial(w.start,w.sample(0,50,16),w.sample(0,51,24),w.sample(0,52,16,True),w.rng(0,30))


def accept(w):
    paid = trial(w)
    return advance(w.start,w.sample(0,10,40),trial=paid,accept_growth=True)


def check_policy(w):
    fixed,cost,steps = advance(w.start,w.sample(0,10,40))
    compare = h.run_path(w,'fixed',MODELS)['log'][0]
    assert np.array_equal([*w.exam(fixed,0),cost,steps],compare[9:13])
    return np.r_[w.exam(fixed,0),cost,steps]


def case(ids):
    w = h.World(*ids)
    n = w.start.n
    a,b = h.u(n),h.u(n+3)
    extra = round(2*b/a)-2
    assert abs((2+extra)*a/(2*b)-1)<.07
    fixed = check_policy(w)
    accepted,price,steps = accept(w)
    pair,choice,obs = w.trial(w.start,0)
    extended = deepcopy(pair[0])
    bill = h.fee(n)
    for _ in range(extra):
        bill += extended.train(w.sample(0,50,16),h.LR)
    bill += 400*a
    signals = np.array([obs[1:3],obs[3:5],[extended.loss(w.sample(0,51,24)),
                                          extended.loss(w.sample(0,52,16,True))]])
    actions = np.array([choice,int((signals[2]-signals[1]) @ np.array([.8,.2])>0)])
    ledger = np.zeros((4,2,4,4))
    law = w.law[0]
    for plan,price0 in enumerate([0,h.fee(n),h.fee(n),bill]):
        for action in (0,1):
            if plan<2:
                net = w.branch(w.start,0,action)
            elif plan==3 and action==0:
                net = deepcopy(extended)
            else:
                net = deepcopy(pair[action])
            for t,clock in enumerate([0,11,12,13]):
                charge = price0 if not t else 0
                reserve = 0 if t else 12000
                mac,updates = h.work(net,w.block(clock,10,40,law),charge,reserve)
                mac += charge+reserve+h.RESERVE
                if plan==2 and action==1 and not t:
                    assert (mac,updates)==(price,steps)
                    np.testing.assert_array_equal(h.pack(net),h.pack(accepted))
                ledger[plan,action,t] = [net.loss(w.block(clock,20,96,law)),
                     net.loss(w.block(clock,21,96,0)),mac,updates]
    return dict(seeds=ids,width=n,law=law,signals=signals,actions=actions,extra=extra,
                ledger=ledger,accepted=h.pack(accepted),fixed=fixed)


def summary(d):
    c = h.loss(d['ledger']).mean(-1)
    i = np.arange(len(c))
    early,late = d['actions'].T
    changed = int((early!=late).sum())
    growth = int(late.sum())
    new = c[i,3,late]
    main = h.family(dict(carry=c[:,1,1]-c[:,2,1],decision=c[i,3,early]-new))
    controls = h.family(dict(original=c[i,2,early]-new,fixed=c[:,0,0]-new))
    cover = min(growth,len(i)-growth,changed)>=12
    primary = cover and all(r['passed'] for r in main.values())
    practical = primary and all(r['passed'] for r in controls.values())
    best = c[:,3].argmin(1)
    return dict(primary=primary,practical=practical,coverage=cover,main=main,controls=controls,
                early_growth=int(early.sum()),late_growth=growth,changed=changed,best_growth=int(best.sum()),
                early_correct=int((early==best).sum()),late_correct=int((late==best).sum()),
                mean_loss=c.mean(0).tolist(),old=d['ledger'][:,:,:,2:,1].mean((0,3)).tolist(),
                policy_loss=[float(c[i,k,action].mean()) for k,action in [(2,early),(3,early),(3,late)]])


def prior(root):
    for group in ('test','confirm'):
        with np.load(root/(group+'.npz'),allow_pickle=False) as z:
            events = z['log']
            seeds = z['seeds']
        with np.load(root/(group+'-weights.npz'),allow_pickle=False) as z:
            hashes = z['hashes']
        for i,ids in enumerate(seeds):
            w = h.World(*ids)
            batch = w.sample(0,10,40)
            for index,(net,mac,steps) in [(7,advance(w.start,batch)),(0,accept(w))]:
                e = events[i,index,0]
                assert e[3]==int(index==0)
                assert np.array_equal(h.fingerprint(h.pack(net)),hashes[i,index,0])
                # Live H17 billed actual memory, the matched panel uses the entire reserve.
                expected = e[11]-e[15]+(12000 if index==0 else 0)
                assert (mac,steps)==(expected,e[12])
        print(group,2*len(seeds),'fixed and accepted first states and budgets reproduced',flush=True)


if __name__=='__main__':
    if not __debug__:
        raise ValueError('Assertions required')
    root = Path(__file__).resolve().parents[1]/'results'
    with np.load(root/'models.npz',allow_pickle=False) as p:
        MODELS = dict(p)
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    prior(root)
    rows = [case((s,i)) for s in range(171301,171305) for i in range(32)]
    d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in d.values())
    np.savez_compressed(out/'records.npz',**d)
    h.write_json(out/'summary.json',summary(d))
    print(len(rows),'fresh fixed and accepted transitions verified per mode')
