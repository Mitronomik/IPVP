"""Generate offline experience and test the frozen policy in paired worlds."""
import csv
import hashlib
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import agent48 as ag

ROOT = Path(__file__).resolve().parents[1]
B47 = ROOT.parent/'B-20261229-47'
sys.path.insert(0,str(B47/'src'))
from run47 import ag as old, read,save,same,restore as old_restore,anchors,outcomes
COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
H,N,FEE = ag.H,1024,.0005
POOL,PATHS = 2**20,65536
RATES = np.array([[0.,1.],[1.,1.],[0.,0.]])
MODES = ['paid','free','blind','denied','frozen','half']
UP,DOWN = .02,.04


def previous(seed):
    path = B47/f'artifacts/method_{seed}.zip'
    h,d = read(path)
    assert int(h['row']['seed'])==seed
    table = old.lookup(old_restore(d))
    return table,hashlib.sha256(path.read_bytes()).hexdigest()


def cases(rng,table,size):
    # Trial records from the changed B47 environment. Skip and use are
    # evaluated on the same extra cases; only training has paired payouts.
    m = rng.integers(2,size=size)
    z = rng.integers(2,size=size)
    p,k,y = outcomes(rng,m)
    current = anchors(rng,m,z)
    donor = anchors(rng,rng.integers(2,size=size),rng.integers(2,size=size))
    return dict(m=m.astype('int8'),p=p,k=k,y=y,current=current,donor=donor)


def gains(d,table):
    cash = (d['y']/64.-.75)*(d['k']>=18)-old.PRICE
    return np.array([((table[2,d[name]].astype(float)-float(table[0,0]))*cash-FEE).mean()
                     for name in ('donor','current')])


def hidden(rng,n,init):
    state = np.full(n,init,'int8')
    tape = np.empty((n,H),'int8')
    for t in range(H):
        state ^= (rng.random(n)<np.where(state==1,DOWN,UP)).astype('int8')
        tape[:,t] = state
    return tape


def fit(seed,table):
    rng = np.random.default_rng([seed,480])
    d = cases(rng,table,POOL)
    payoff = gains(d,table)
    digest = hashlib.sha256()
    for a in d.values():
        digest.update(a.tobytes())
    del d
    # Full reconciliation in historical training logs. Count transitions
    # between actual observations at each lag. No analytic transition law
    # is passed to the agent.
    records = np.stack([hidden(rng,PATHS,s).sum(0) for s in (0,1)])
    delivery = (rng.random((3,2,128))<RATES[:,:,None]).sum(2)
    net,data = ag.train(rng,payoff,records/PATHS,delivery/128.)
    data.update(gain=payoff,counts=records,delivery=delivery,
                signature=np.frombuffer(digest.digest(),'uint8'))
    return net,data


def restore(d):
    return {k:d['net_'+k] for k in 'ubvdwe'}


def simulate(seed,net,table):
    rng = np.random.default_rng([seed,481])
    state = hidden(rng,N,0)
    d = cases(rng,table,(N,H))
    # p and the random archives can be regenerated from the seed. Store the
    # realized probes and counterfactual package decisions for both actions.
    probe = np.where(state,d['current'],d['donor'])
    buy = table[2,probe]
    base = table[0,0]
    change = buy.astype(float)-float(base)
    money = change*((d['y']/64.-.75)*(d['k']>=18)-old.PRICE)-FEE
    data = dict(state=state,probe=probe,buy=buy,k=d['k'],y=d['y'],
                base=np.array(base),cash=money.astype('float32'))
    eligible = rng.random((N,H))<.5
    draws = rng.random((N,H))<1/16
    trace = []
    for mode in MODES:
        rates = dict(free=(1.,1.),blind=(0.,0.),half=(0.,.5)).get(mode,(0.,1.))
        def request(t,act):
            reveal = act
            if mode=='free':
                reveal = np.ones_like(act)
            elif mode in ('blind','denied'):
                reveal = np.zeros_like(act)
            elif mode=='half':
                reveal = act & eligible[:,t]
            return np.where(reveal,state[:,t],-1)
        trace.append(ag.play(net,N,rates,request,mode=='frozen'))
    last = np.zeros(N,bool)
    ext = np.zeros((N,H),bool)
    for t in range(H):
        ext[:,t] = last | draws[:,t]
        last = np.where(ext[:,t],state[:,t]==1,last)
    data.update(trace=np.stack(trace),external=ext,eligible=eligible,draws=draws)
    return data


def job(args):
    row,mode = args
    seed = int(row['seed'])
    table,sha = previous(seed)
    path = ROOT/f'artifacts/resume_{seed}.zip'
    meta = dict(row=row,base=sha,horizon=H,paths=PATHS,pool=POOL,n=N,modes=MODES,
                code='use + 2*(receipt+1)',fee=FEE,up=UP,down=DOWN,
                rounds=ag.ROUNDS,updates=ag.UPDATES)
    net,data = fit(seed,table)
    data.update(simulate(seed,net,table))
    if mode=='fit':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
