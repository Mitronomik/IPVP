"""19 / 19T. Each call fits one gate, evaluates both tasks, or verifies a prior run."""
import io, itertools, sys, zipfile, hashlib
import numpy as np
from scipy.special import expit
from cohort import ROOT, P, OLD, POOL
sys.path.append(str(OLD / 'src'))
from apparatus import read, save, same

PRE, POST, WORLDS = 48, 32, 96
D, GENERATIONS, POP, TRACES = 34, 48, 48, 48
CONDS = ['stable', 'one', 'two', 'noise10', 'step', 'ramp', 'eight', 'broken']
FIXED = [1., .98, .95, .9, .8, .6]
RULES = ['net'] + ['g%g' % g for g in FIXED] + ['initial', 'bayes']
CONTROL = ['sum', 'net', 'g0.8']
R = np.array([.002,.009,.035,.095])


def gate(w, s, n, f, x):
    # Leading axis is policy, all remaining dimensions are independent streams.
    m = (s + .5)/(n + 1.)
    a = np.stack([abs(x-m), abs(x-f), abs(f-m), n/(n+8.), abs(m-.5)], -1)
    a = a.reshape(len(w), -1, 5)
    h = np.tanh(a @ w[:, :20].reshape(-1,5,4) + w[:,None,20:24])
    z = h @ w[:,24:28,None] + a @ w[:,28:33,None] + w[:,None,33:]
    return expit(z.reshape(s.shape))


def practice(rng):
    p = rng.uniform(.08,.32,TRACES)
    high = rng.random(TRACES)<.5
    noise_left = np.zeros(TRACES, int)
    rows = []
    for t in range(72):
        if t:
            high ^= rng.random(TRACES)<.018
        noise_left = np.where(rng.random(TRACES)<.025, rng.integers(1,3,TRACES), noise_left)
        rows.append((rng.random(TRACES)<p) ^ high ^ (noise_left>0))
        noise_left -= 1
    return np.array(rows)


def train(seed):
    rng = np.random.default_rng(seed+7)
    centre = rng.normal(0,.35,D)
    centre[-1] = 3.
    sigma = np.full(D,.85)
    history, inputs, losses, draws = [centre.copy()], [], [], []
    for _ in range(GENERATIONS):
        w = rng.normal(centre,sigma,(POP,D))
        w[0] = centre
        data = practice(rng)
        s = np.zeros((POP,TRACES))
        n = s.copy()
        f = s+.5
        loss = s.copy()
        for x in data.astype(float):
            loss += (x - (s+.5)/(n+1))**2
            g = gate(w,s,n,f,x)
            s, n, f = g*s+x, g*n+1, .65*f+.35*x
        loss = loss.mean(1)/len(data)
        elite = w[loss.argsort(kind='stable')[:9]]
        centre = .25*centre+.75*elite.mean(0)
        sigma = np.maximum(.045,.35*sigma+.65*elite.std(axis=0))
        history.append(centre.copy())
        draws.append(w)
        losses.append(loss)
        inputs.append(data)
    return dict(centres=np.array(history), candidates=np.array(draws), train_x=np.array(inputs),
                train_mse=np.array(losses), weights=centre)


def twins(seed):
    rng = np.random.default_rng(seed+11)
    u = rng.random((PRE+POST,WORLDS,2))
    p = np.array([.12,.88])
    pre = u[:PRE] < p
    base = u[PRE:] < p
    x = np.repeat(base[None],len(CONDS),axis=0)
    truth = np.tile(p, (len(CONDS),POST,1))
    for j,k in [(1,1),(2,2),(4,POST),(6,8),(7,POST)]:
        x[j,:k] ^= True
    x[3] ^= rng.random(base.shape)<.1
    truth[4] = 1-p
    truth[5] = p+np.minimum(1,np.arange(1,POST+1)[:,None]/16)*(1-2*p)
    x[5] = u[PRE:]<truth[5,:,None,:]
    return dict(pre=pre, reports=x, truth=truth)


def observe(data, w, fixed=None):
    s = np.zeros((1,WORLDS,2))
    n, f = s.copy(), s+.5
    for x in data['pre'].astype(float):
        g = fixed if fixed is not None else gate(w,s,n,f,x)
        s,n,f = g*s+x, g*n+1, .65*f+.35*x
    old = n.copy()
    initial = np.stack([s[0],n[0],f[0]])
    s,n,f,old = [np.repeat(a[:,None],len(CONDS),axis=1) for a in (s,n,f,old)]
    out = []
    for x in data['reports'].swapaxes(0,1).astype(float):
        g = np.full_like(s,fixed) if fixed is not None else gate(w,s,n,f,x)
        s,n,f,old = g*s+x, g*n+1, .65*f+.35*x, g*old
        out.append(np.stack([(s+.5)/(n+1),g,old/n])[:,0])
    return initial, np.stack(out,2)


def bayes(data):
    # Posterior probability of being in the high regime, uniform initial prior.
    q = np.full((len(CONDS), WORLDS,2),.5)
    out = []
    for t in range(PRE+POST):
        x = data['pre'][t] if t<PRE else data['reports'][:,t-PRE]
        b = np.where(x,.88,.12)
        q = q*b/(q*b+(1-q)*(1-b))
        q = .018+.964*q
        if t>=PRE:
            out.append(.12+.76*q)
    return np.stack(out,1)


def direct(seed, train_data):
    a = twins(seed)
    w = train_data['weights'][None]
    state, (pred,g,mass) = observe(a,w)
    assert np.array_equal(pred[2,:2],pred[4,:2]) and np.array_equal(pred[4],pred[7])
    assert np.array_equal(pred[6,:8],pred[4,:8])
    # Donor paths are recorded under natural operation. Recipients keep their own reports.
    s,n = state[:2]
    exchanged = []
    for t in range(POST):
        other = g[[4,0],t]
        s,n = other*s + a['reports'][[0,4],t], other*n+1
        exchanged.append((s+.5)/(n+1))
    a.update(state=state, prediction=pred.astype('f4'), gate=g.astype('f4'),
             old_mass=mass.astype('f4'), swapped=np.stack(exchanged,1).astype('f4'))
    # Retain exact time courses of control MSE and individual decisions.
    controls = [observe(a,w,v)[1][0] for v in FIXED]
    controls += [observe(a,train_data['centres'][:1])[1][0],bayes(a)]
    all_pred = np.array([pred]+controls,dtype='f4')
    a['mse'] = ((all_pred-a['truth'][:,:,None,:])**2).mean((3,4))
    a['side'] = np.sign(all_pred-.5).astype('i1')
    return a


def neural(p, feat):
    # Same 18S policy definition as ../B-20261228-18/src/split.py.
    x = feat.reshape(-1,3)
    h = np.tanh(x @ p[:9].reshape(3,3) + p[9:12])
    return (h @ p[12:15,None] + x @ p[15:18,None] + p[18]).reshape(feat.shape[:-1])


def active(seed, w, parent):
    rng = np.random.default_rng(seed+17)
    rank = np.array(list(itertools.permutations(range(4)))*4,dtype='u1')
    rng.shuffle(rank)
    r = R[rank]
    journal = rng.random((PRE,WORLDS,4)) < (1-(1-r)**4)
    draws = rng.random((96,WORLDS,4))
    events = np.stack([draws<r,draws<r])
    events[1,48:] = draws[48:]<R[np.array([3,1,2,0])[rank]]
    shape = (2,len(CONTROL),WORLDS,4)
    age = np.zeros(shape)
    stale = np.zeros(shape,bool)
    s = age + journal.sum(0)
    n = age + PRE
    exposure = age + 4*PRE
    f = age + .5
    for x in journal:
        f = .65*f+.35*x
    gap, left = 0,24
    actions = np.full((*shape[:-1],96),4,'u1')
    hits = np.zeros_like(actions)
    losses = hits.copy()
    keep = np.ones_like(actions,dtype='f4')
    for t in range(96):
        age += 1
        gap += 1
        stale |= events[:,None,t]
        when = np.array([np.log1p(gap),np.log(max(1,left)/(96-t)),0.])
        if left and neural(parent[:19],when)>0:
            feat = np.stack([np.log1p(age),np.log1p(80*s/np.maximum(exposure,1)),np.zeros_like(age)],-1)
            pick = neural(parent[19:],feat).argmax(-1)
            chosen = pick[...,None]==np.arange(4)
            x = (chosen & stale).astype(float)
            g = np.ones_like(s)
            g[:,1] = gate(w[None],s[:,1],n[:,1],f[:,1],x[:,1])
            g[:,2] = .8
            g[~chosen] = 1.
            keep[...,t] = g.min(-1)
            s,n,exposure = g*s+x, g*n+chosen, g*exposure+age*chosen
            f = np.where(chosen,.65*f+.35*x,f)
            age[chosen] = 0
            stale[chosen] = False
            actions[...,t] = pick
            hits[...,t] = x.sum(-1)
            gap, left = 0,left-1
        losses[...,t] = stale.sum(-1)
    assert np.array_equal(actions[0,...,:48],actions[1,...,:48])
    assert np.all((actions<4)==(actions[0,0,0]<4))
    return dict(rank=rank,journal=journal,events=events,actions=actions,found=hits,
                losses=losses,keep=keep,policy=parent)


def path(i):
    return ROOT / f"artifacts/run_{POOL[i]['seed']}.zip"


def run(i, mode):
    assert i in range(len(POOL)) and mode in ('fit','verify')
    file = path(i)
    if mode=='fit':
        assert not file.exists()
    info = POOL[i]
    seed = info['seed']
    src = P / f"artifacts/split_{info['parent']}.zip"
    with zipfile.ZipFile(src) as z:
        parent = np.load(io.BytesIO(z.read('policy.npy')),allow_pickle=False)
    assert parent.shape==(38,)
    meta = dict(**info, training=seed+7, testing=seed+11, transfer=seed+17,
                conditions=CONDS, rules=RULES, active=CONTROL, scenarios=['stable','switch'],
                parent_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
    arrays = train(seed)
    arrays.update(direct(seed,arrays))
    arrays.update(active(seed,arrays['weights'],parent))
    if mode=='fit':
        save(file,meta,arrays)
    m,y = read(file)
    assert m==meta
    same(arrays,y)
    print(i,seed,mode,'OK',meta['parent_sha256'],hashlib.sha256(file.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
