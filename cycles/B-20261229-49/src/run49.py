"""Generate archived trials and paired tests. No analytic teacher in fitting."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys,csv,hashlib
import agent49 as ag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261228-15/src'))
from apparatus import read,save,same
COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
COST = .00125
TRAIN,N = 2**17,1024
START = [0,0,0,1,1,3,4,6,8,12,16,24,32,48,64,96,112,128]
CONDITIONS = [(0,0),(1,2),(50,100),(0,2),(0,100),(100,100)]
TAGS = ['full','share']


def parent(seed):
    file = ROOT.parent/f'B-20261229-48/artifacts/resume_{seed}.zip'
    h,d = read(file)
    assert int(h['row']['seed'])==seed
    return d['gain']+h['fee']-COST,hashlib.sha256(file.read_bytes()).hexdigest()


def archive(seed):
    rng = np.random.default_rng([seed,490])
    n = rng.choice(START,TRAIN).astype('int32')
    q = rng.random(TRAIN)
    k = rng.binomial(n,q).astype('int32')
    answers = (rng.random((TRAIN,ag.LIMIT))<q[:,None]).astype('int8')
    label = rng.binomial(64,q)/64.
    return n,k,answers,label


def restore(d,tag):
    return tuple({k:d[tag+'_'+name+'_'+k] for k in 'ubvdwe'} for name in ['rate','check'])


def test_tape(seed):
    rng = np.random.default_rng([seed,492])
    k,n = np.repeat(np.array(CONDITIONS),N,axis=0).T
    # Conditional generation given the selected histories. Never an input.
    q = rng.beta(1+k,1+n-k)
    ans = (rng.random((len(k),ag.LIMIT))<q[:,None]).astype('int8')
    future = rng.binomial(16,q).astype('int8')
    return dict(n=n.astype('int16'),k=k.astype('int16'),q=q,answers=ans,future=future)


def job(args):
    row,mode = args
    seed = int(row['seed'])
    g,sha = parent(seed)
    path = ROOT/f'artifacts/evidence_{seed}.zip'
    meta = dict(row=row,base=sha,train=TRAIN,n=N,order=[list(v) for v in CONDITIONS],
                prices=[ag.FEE,COST],codes=['bypass','use','probe'],missing=-1)
    examples = archive(seed)
    digest = hashlib.sha256()
    for a in examples:
        digest.update(a.tobytes())
    tape = test_tape(seed)
    d = dict(**tape,gain=g,signature=np.frombuffer(digest.digest(),'uint8'))
    for tag in TAGS:
        nets,weights = ag.train(seed,*examples,g,tag=='full')
        trace,final = ag.run(nets,g,tape['k'],tape['n'],16,tag=='full',
                             lambda ix,t:tape['answers'][ix,t])
        d.update({tag+'_'+key:v for key,v in dict(**weights,trace=trace,final=final).items()})
    if mode=='fit':
        save(path,meta,d)
    h,r = read(path)
    assert h==meta
    same(d,r)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
