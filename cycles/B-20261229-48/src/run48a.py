"""No preliminary receipt counts. Only observed deliveries update the inputs."""
from run48 import (ROOT,COHORT,ag,N,H,hidden,cases,previous,read,save,same,
                   restore,FEE,old,hashlib,sys,ProcessPoolExecutor,np)
from reference48 import grid

PANEL = [r for r in COHORT if (r['group'],r['origin'])==('main','16')]
SETTINGS = [(k,p) for p in (.5,.25,.75) for k in ('update','fixed','blind','free')]+[('known',.5)]
R = {'update':(0,1),'fixed':(0,1),'known':(0,1),'blind':(0,0),'free':(1,1)}


def policies(net,kind,prior,cache):
    # For deterministic delivery the sample mean is either unknown or the
    # last observed indicator. A bit in seen denotes actual use of that action.
    out = []
    for seen in range(4):
        rates = tuple(R[kind][a] if kind=='known' or (kind!='fixed' and seen & (1<<a))
                      else prior for a in range(2))
        if rates not in cache:
            cache[rates] = grid(net,rates)
        out.append(cache[rates])
    return np.stack(out)


def act(pi,steps,reveal):
    last,age,seen = np.zeros((3,steps),int)
    trace = np.empty((steps,H),'uint8')
    for t in range(H):
        use = pi[seen,t,last,age].astype(int)
        reply = reveal(t,use)
        seen |= 1<<use
        age = np.where(reply<0,age+1,0)
        last = np.where(reply<0,last,reply)
        trace[:,t] = use+2*(reply+1)
    return trace


def simulate(net,seed,table,tag=482):
    rng = np.random.default_rng([seed,tag])
    state = hidden(rng,N,0)
    cases0 = cases(rng,table,state.shape)
    probe = np.where(state,cases0['current'],cases0['donor'])
    buy = table[2,probe]
    money = (buy.astype(float)-float(table[0,0]))*((cases0['y']/64.-.75)*
              (cases0['k']>=18)-old.PRICE)-FEE
    cuts = np.arange(9,41)
    events = (np.arange(1,H+1)[None,:]>=cuts[:,None]).astype('int8')
    worlds = np.concatenate((state,np.zeros((1,H),'int8'),events))
    records = []
    cache = {}
    for kind,p in SETTINGS:
        pi = policies(net,kind,p,cache)
        def reveal(t,action):
            return np.where(np.array(R[kind])[action.astype(int)]>0,worlds[:,t],-1)
        trace = act(pi,len(worlds),reveal)
        if kind=='known':
            assert np.array_equal(trace,ag.play(net,len(worlds),(0,1),reveal))
        # Replay against explicit sample means, without access to the regime.
        n = np.zeros((len(worlds),2),int)
        got = np.zeros_like(n)
        last,age = np.zeros((2,len(worlds)),int)
        for t in range(H):
            rates = np.divide(got,n,out=np.full_like(n,p,dtype=float),where=n>0)
            if kind=='known':
                rates[:] = (0,1)
            elif kind=='fixed':
                rates[:] = p
            use = trace[:,t].astype(int)%2
            assert np.array_equal(use,ag.decide(net,H-t,last,age+1,*rates.T))
            reply = trace[:,t].astype(int)//2-1
            n[np.arange(len(n)),use] += 1
            got[np.arange(len(n)),use] += reply>=0
            last = np.where(reply>=0,reply,last)
            age = np.where(reply>=0,0,age+1)
        records.append(trace)
    for i in [0,4,8]:
        a,b = records[i]%2,records[i+2]%2
        before = (np.cumsum(a,axis=1)-a)==0
        assert np.array_equal(a[before],b[before])
    return dict(trace=np.stack(records),state=state,cuts=cuts,probe=probe,
                buy=buy,k=cases0['k'],y=cases0['y'],cash=money.astype('float32'))


def job(args):
    row,mode = args
    seed = int(row['seed'])
    base = ROOT/f'artifacts/resume_{seed}.zip'
    path = ROOT/f'artifacts/cold_{seed}.zip'
    h,d = read(base)
    table,sha = previous(seed)
    assert h['base']==sha
    meta = dict(row=row,base=hashlib.sha256(base.read_bytes()).hexdigest(),
                settings=[list(s) for s in SETTINGS],n=N)
    data = simulate(restore(d),seed,table)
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
