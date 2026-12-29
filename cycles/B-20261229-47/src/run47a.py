"""Interventions only after a proposed skip, plus full-feedback diagnostic."""
import numpy as np
from run47 import (ROOT, COHORT, read, save, same, restore, outcomes, anchors, ag, Q,
                   S,T,ProcessPoolExecutor,hashlib,sys)

PANEL = [r for r in COHORT if (r['group'],r['origin'])==('main','16')]
CONDITIONS = ('stable','change','absent')
ARMS = ('original','update','discard','full')


def independent(seed):
    rng = np.random.default_rng([seed,472])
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


def offers(d):
    right = (d['live']==2)[:,None]
    def make(a,b):
        return np.stack((d['pair'],np.where(right,a,b),np.where(right,b,a)),axis=2)
    a = np.where(np.arange(T)>=d['cut'][:,None],d['dummy'],d['a1'])
    return np.concatenate([make(d['a0'],d['b0']),make(d['a1'],d['b1']),make(a,d['b1'])])


def intervene(nets,d,seed,panel):
    rng = np.random.default_rng([seed,473,panel])
    schedule = (rng.random((S,T))<1/16)*rng.integers(1,4,size=(S,T))
    shown = offers(d)
    y = np.concatenate([d['y0'],d['y1'],d['y1']])
    L = len(shown)
    N = L*len(ARMS)
    rows = np.arange(N)
    base = rows%L
    policy = rows//L
    table = ag.lookup(nets)
    memory = np.zeros((N,4,ag.WINDOW))
    count = np.zeros((N,4),int)
    total = np.zeros((N,4))
    trace = np.zeros((N,T),'uint8')
    full = rows[policy==3]
    for t in range(T):
        n = np.minimum(count,ag.WINDOW)
        v = np.full((N,4),max(0.,float(nets['prior'])))
        v[:,1] = ag.forward(nets['old'],ag.features(n[:,1],total[:,1]))[0][:,0]/200
        args = ag.features(n[:,2:].ravel(),total[:,2:].ravel())
        v[:,2:] = ag.forward(nets['new'],args)[0].reshape(N,2)/200
        a = (v-ag.COST).argmax(1)
        trial = schedule[rows%S,t]
        force = ((policy==1)|(policy==2)) & (a==0) & (trial>0)
        a[force] = trial[force]
        take = rows[a>0]
        receipt = np.zeros(N,int)
        receipt[take] = shown[base[take],t,a[take]-1]
        decision = table[a,receipt]
        trace[:,t] = a+4*decision+8*force
        single = rows[(policy!=3)&(a>0)&~((policy==2)&force)]
        ix = np.concatenate([single,np.repeat(full,3)])
        arm = np.concatenate([a[single],np.tile(np.arange(1,4),len(full))])
        b = table[arm,shown[base[ix],t,arm-1]]
        value = ag.feedback(b,y[base[ix],t])
        k = count[ix,arm]%ag.WINDOW
        total[ix,arm] += value-memory[ix,arm,k]
        memory[ix,arm,k] = value
        count[ix,arm] += 1
    trace = trace.reshape(len(ARMS),len(CONDITIONS),S,T)
    for code in (1,2):
        forced = trace[code]>=8
        mask = np.cumsum(forced,axis=-1)==0
        assert np.array_equal(trace[0][mask],trace[code][mask])
        assert np.array_equal(trace[code][forced]%4,np.broadcast_to(schedule,forced.shape)[forced])
    assert np.array_equal(trace[0][trace[2]<8],trace[2][trace[2]<8])
    return trace,schedule.astype('uint8')


def job(args):
    row,mode = args
    seed = int(row['seed'])
    base = ROOT/f'artifacts/method_{seed}.zip'
    path = ROOT/f'artifacts/feedback_{seed}.zip'
    _,d = read(base)
    nets = restore(d)
    new = independent(seed)
    trace0,sch0 = intervene(nets,d,seed,0)
    assert np.array_equal(trace0[0],d['trace'][[0,1,3]])
    trace1,sch1 = intervene(nets,new,seed,1)
    data = dict(**new,trace0=trace0,trace1=trace1,schedule0=sch0,schedule1=sch1)
    meta = dict(row=row,base=hashlib.sha256(base.read_bytes()).hexdigest(),
                conditions=list(CONDITIONS),arms=list(ARMS),code='method + 4*buy + 8*forced')
    if mode=='collect':
        save(path,meta,data)
    h,r = read(path)
    assert h==meta
    same(data,r)
    return f'{seed} {mode} OK {len(r)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'


if __name__=='__main__':
    mode = sys.argv[1]
    assert mode in ('collect','replay') and len(PANEL)==13
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in PANEL]):
            print(report,flush=True)
