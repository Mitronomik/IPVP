"""Stationary training archives and coupled hidden changes in test streams."""
import csv
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import numpy as np
import agent47 as ag

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261228-15/src'))
from apparatus import read,save,same

COHORT = list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
PROFILES = [[[24,24],[35,13]], [[33,7,3,1,1,1,1,1],[37,4,2,1,1,1,1,1]]]
Q = np.array([23/191,1346/(48*191)])
S,T,POOL = 16,3072,2**20
MODES = ('stable','change','restored','absent')
# A uniformly chosen row yields a size-biased parent multiplicity.
STAR = np.array([[np.repeat(r,r)-1 for r in pair] for pair in PROFILES],dtype='uint8')


def anchors(rng,m,z):
    return STAR[m,z,rng.integers(48,size=m.shape)]


def outcomes(rng,m):
    count = np.where(m==0,8,32)
    p = rng.beta(3+.75*count,1+.25*count)
    extra = rng.binomial(24,p).astype('uint8')
    final = rng.binomial(64,p).astype('uint8')
    return p,extra,final


def sample(rng,stable):
    z = rng.integers(2,size=POOL)
    m = z if stable else rng.integers(2,size=POOL)
    _,extra,y = outcomes(rng,m)
    pair = rng.binomial(ag.PAIRS,Q[z]).astype('int16')
    star = anchors(rng,m,z)
    other = star[rng.permutation(POOL)]
    pay = (extra>=18)*(y/64.-.75)-ag.PRICE
    return pair,star,other,y,pay


def memories(rng,pools,table,old):
    # Bootstrap stationary histories. Targets are average realized payoffs of
    # fresh tasks from each corresponding archive, independent of history.
    ns,totals,targets = [],[],[]
    for stable,(pair,star,other,y,pay) in enumerate(pools):
        probes = [(pair,32768 if stable else 16384)] if old else [(star,12288),(other,12288)]
        for signal,size in probes:
            b = table[1 if old else 2,signal]
            fb = ag.feedback(b,y)
            reward = b*pay
            n = rng.integers(1,ag.WINDOW+1,size)
            n[:size//8] = 0
            n[size//8:size//4] = ag.WINDOW
            previous = rng.integers(POOL,size=(size,ag.WINDOW),dtype='int32')
            total = (fb[previous]*(np.arange(ag.WINDOW)<n[:,None])).sum(1)
            future = rng.integers(POOL,size=(size,256),dtype='int32')
            ns.append(n)
            totals.append(total)
            targets.append(reward[future].mean(1))
    return tuple(np.concatenate(v) for v in (ns,totals,targets))


def train(seed):
    rng = np.random.default_rng([seed,470])
    pools = [sample(rng,stable) for stable in (False,True)]
    nets,data = {},{}
    pay = np.concatenate([p[-1] for p in pools])
    nets['prior'] = np.array(pay.mean())
    data['prior'] = nets['prior']
    for i,k in enumerate(['pair','anchor']):
        signal = np.concatenate([p[i] for p in pools])
        nets[k],data[k+'_loss'] = ag.fit_packet(rng,k,signal,pay)
    table = ag.lookup(nets)
    del pools
    pools = [sample(rng,stable) for stable in (False,True)]
    for k in ['old','new']:
        examples = memories(rng,pools,table,k=='old')
        nets[k],data[k+'_loss'] = ag.fit_selector(rng,*examples)
        data[k+'_sha'] = np.frombuffer(hashlib.sha256(np.column_stack(examples).tobytes()).digest(),'uint8')
    for tag in ('pair','anchor','old','new'):
        data.update({tag+'_'+key:v for key,v in nets[tag].items()})
    return nets,data


def restore(d):
    return dict(prior=d['prior'],**{tag:{key:d[tag+'_'+key] for key in 'ubvdwe'}
                for tag in ('pair','anchor','old','new')})


def tape(seed):
    rng = np.random.default_rng([seed,471])
    cut = rng.integers(1024,1537,size=S)
    live = rng.permutation(np.repeat([2,3],S//2))
    z = rng.integers(2,size=(S,T))
    after = np.arange(T)>=cut[:,None]
    m = np.where(after,rng.integers(2,size=(S,T)),z)
    pair = rng.binomial(ag.PAIRS,Q[z]).astype('int16')
    d = dict(cut=cut,live=live,z=z.astype('uint8'),m=m.astype('uint8'),pair=pair)
    for i,world in enumerate([z,m]):
        p,k,y = outcomes(rng,world)
        d[f'p{i}'],d[f'k{i}'],d[f'y{i}'] = p.astype('float32'),k,y
        d[f'a{i}'] = anchors(rng,world,z)
        dz = rng.integers(2,size=z.shape)
        dm = dz if not i else np.where(after,rng.integers(2,size=z.shape),dz)
        d[f'b{i}'] = anchors(rng,dm,dz)
    for key in 'pkyab':
        d[key+'1'][~after] = d[key+'0'][~after]
    d['dummy'] = anchors(rng,rng.integers(2,size=z.shape),rng.integers(2,size=z.shape))
    return d


def run(nets,d):
    ids = np.arange(S)
    right = (d['live']==2)[:,None]
    def offers(a,b):
        return np.stack((d['pair'],np.where(right,a,b),np.where(right,b,a)),axis=2)
    stable = offers(d['a0'],d['b0'])
    changed = offers(d['a1'],d['b1'])
    absent = offers(np.where(np.arange(T)>=d['cut'][:,None],d['dummy'],d['a1']),d['b1'])
    streams = np.concatenate([stable,changed,changed,absent])
    y = np.concatenate([d['y0'],d['y1'],d['y1'],d['y1']])
    def inspect(t,ix,arm):
        return streams[ix,t,arm-1]
    def settle(t,method,buy):
        result = y[:,t].copy()
        ix = ids[method[2*S:3*S]==1]
        result[2*S+ix] = d['y0'][ix,t]
        return result
    return ag.play(nets,len(streams),T,inspect,settle).reshape(len(MODES),S,T)


def job(args):
    row,mode = args
    seed = int(row['seed'])
    path = ROOT/f'artifacts/method_{seed}.zip'
    meta = dict(row=row,streams=S,length=T,pool=POOL,modes=list(MODES),profiles=PROFILES,
                code='method + 4 * buy',arms=['skip','pairs','anchor1','anchor2'])
    nets,data = train(seed)
    d = tape(seed)
    data.update(d,trace=run(nets,d))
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
