"""Build independent learning logs from B49, fit and save both candidates."""
import csv,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
B49 = ROOT.parent/'B-20261229-49'
sys.path.insert(0,str(B49/'src'))
from run49 import ag,save,read,same,restore
import agent50 as adapt

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
N = 65536
SIZES = [0,0,0,0,1,2,4,8,16,32,100]
ARMS = ['delayed','selected','signal']


def parent(seed):
    file = B49/f'artifacts/evidence_{seed}.zip'
    h,d = read(file)
    assert int(h['row']['seed'])==seed
    return restore(d,'full'),d['gain'],hashlib.sha256(file.read_bytes()).hexdigest()


def generate(seed,stream,signal):
    rng = np.random.default_rng([seed,stream])
    n = rng.choice(SIZES,N)
    q = rng.random(N)
    k = rng.binomial(n,q)
    code = rng.integers(2,size=N)
    noise = rng.uniform(-.38,.38,N)
    if signal:
        q = np.where(n==0,.5+.088*(2*code-1)+noise,q)
    x = ag.inputs(k,n,True)
    x[n==0,0] = 2*code[n==0]-1
    y = (rng.random(N)<q).astype('int8')
    return x,y


def observed(x,y,rate,g,selected):
    if not selected:
        return x,y
    keep = ag.apply(ag.forecast(rate,x),g)
    return x[keep],y[keep]


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.tobytes())
    return np.frombuffer(h.digest(),'uint8')


def job(args):
    row,mode,extra = args
    seed = int(row['seed'])
    (rate,_),g,base = parent(seed)
    meta = dict(row=row,base=base,n=N,arms=ARMS,steps=adapt.STEPS,
                stats=['brier_gain','brier_se','cash_gain','cash_se'],
                actions=['frequency','size'],keep=-1)
    dest = ROOT/'A' if extra else ROOT
    lr = .04 if extra else .007
    if extra:
        meta['lr'] = lr
    data = dict(gain=g)
    for arm in ARMS:
        logs = []
        for stream in (500,501):
            raw = generate(seed,stream,arm=='signal')
            obs = observed(*raw,rate,g,arm=='selected')
            data[f'{arm}_{stream}_raw'] = digest(*raw)
            data[f'{arm}_{stream}_seen'] = digest(*obs)
            logs.append(obs)
        result = adapt.learn(seed,rate,g,*logs,lr=lr)
        data[arm+'_rows'] = np.array([len(y) for x,y in logs])
        data.update({arm+'_'+k:v for k,v in result.items()})
    file = dest/f'artifacts/repair_{seed}.zip'
    if mode=='fit':
        save(file,meta,data)
    h,d = read(file)
    assert h==meta
    same(d,data)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(file.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay') and sys.argv[3:] in ([],['A'])
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode,sys.argv[3:]==['A']) for row in COHORT]):
            print(report,flush=True)
