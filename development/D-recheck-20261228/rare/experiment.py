"""D-recheck-02. Run once in a new directory. No test outcomes enter training."""
from pathlib import Path
import numpy as np
import sys, platform, json

WORLDS = ['stable', 'swap', 'partial', 'silent']
K = np.array([1,4,8,16])
N, T = 384,192
ROOT = Path(__file__).resolve().parent
RAW = ROOT / 'raw'

def rng(s):
    return np.random.Generator(np.random.PCG64(s))

def save(name, **kwargs):
    RAW.mkdir(exist_ok=True)
    with (RAW/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f, **kwargs)

def observations(choices, votes, y):
    """Only the chosen triple and the final outcome enter a record."""
    disagreement = votes.max(-1) != votes.min(-1)
    right = (votes.sum(-1) >= 2) == y
    return (choices + 2*disagreement + 4*right).astype(np.uint8)

def features(mem):
    # Count occurrences, disputes and correct answers in each nested window.
    tokens = np.arange(8)[:,None]
    ind = (tokens & 1) == np.array([0,1])
    tab = (ind[:,:,None] * ((tokens & np.array([0,2,4])) > 0)[:,None,:]).astype(np.int16)
    tab[:,:,0] = ind
    counts = tab[mem[:,::-1]].cumsum(axis=1, dtype=np.int16)[:,K-1]
    return (counts.transpose(0,2,1,3)/K[None,None,:,None]).reshape(-1,2,12)

def design(mem, candidate):
    x = features(mem)
    ix = np.arange(len(mem))
    return np.column_stack((x[ix,candidate],x[ix,1-candidate]))

def fit_sample(rep):
    g = rng(61000+rep)
    n = 131072
    # Use integer prefix parity to define the random processes.
    def parity(p):
        flips = g.random((n,17)) < p
        flips[:,0] = g.random(n) < .5
        return (flips.cumsum(1)%2).astype(np.uint8)
    good = parity(1/192)
    arm = parity(1/8)
    arm[:,16] = g.integers(2,size=n,dtype=np.uint8)
    y = g.integers(2,size=(n,17),dtype=np.uint8)
    err = g.random((n,17,3)) < 1/6
    err[:,:,1:] = np.where((arm==good)[:,:,None],err[:,:,1:],err[:,:,:1])
    votes = err ^ y[:,:,None]
    record = observations(arm, votes, y)
    # Store every training observation (three bits, truth, arm) in 5 bits.
    packed = (arm + 2*y + 4*votes[:,:,0] + 8*votes[:,:,1] + 16*votes[:,:,2]).astype('u1')
    save('train'+str(rep), events=packed)
    return design(record[:,:16],arm[:,16]), (record[:,16]>>2).astype(float)

def forward(x,w):
    a,b,c,d = w
    h = np.tanh(x @ a + b)
    return h, 1/(1+np.exp(-(h@c+d)))

def train(rep):
    x,y = fit_sample(rep)
    g = rng(71000+rep)
    w = [g.normal(size=(24,32))/np.sqrt(24),np.zeros(32),g.normal(size=32)/np.sqrt(32),np.zeros(1)]
    m,v = [[np.zeros_like(p) for p in w] for _ in range(2)]
    losses = []
    step = 0
    for _ in range(12):
        for idx in g.permutation(len(y)).reshape(-1,512):
            step += 1
            X, target = x[idx],y[idx]
            h,p = forward(X,w)
            losses.append(-np.mean(target*np.log(p)+(1-target)*np.log1p(-p)))
            e = (p-target)/len(p)
            dh = (1-h*h)*(e[:,None]*w[2])
            for j,grad in enumerate([X.T@dh,dh.sum(0),h.T@e,np.array([e.sum()])]):
                m[j] = .9*m[j]+.1*grad
                v[j] = .999*v[j]+.001*grad**2
                w[j] -= .003*(m[j]/(1-.9**step))/(np.sqrt(v[j]/(1-.999**step))+1.e-8)
    assert np.isfinite(losses).all()
    save('net'+str(rep),a=w[0],b=w[1],c=w[2],d=w[3],bce=np.array(losses))
    return w

def one(s):
    g = rng(s)
    u,v = g.integers(32,80),g.integers(112,160)
    y = g.integers(2,size=T+16,dtype=np.uint8)
    x = (g.random((T+16,5)) < 1/6) ^ y[:,None]
    cp = np.repeat(x[:,:1],2,axis=1)
    mix = np.where(g.random(cp.shape)<.15,x[:,3:],cp)
    base = np.column_stack((x[:,:3],cp))
    swap = base.copy()
    section = slice(u+16,v+16)
    swap[section,1:] = base[section,1:][:,[2,3,0,1]]
    partial = np.column_stack((x[:,:3],mix))
    partial[section,1:] = partial[section,1:][:,[2,3,0,1]]
    silent = base.copy()
    silent[section,3:] = y[section,None]
    return u,v,y,base,swap,partial,silent

def signals():
    return dict(zip(['u','v','y']+WORLDS,map(np.stack,zip(*(one(s) for s in range(82001,82001+N))))))

def scores(w,mem):
    x = features(mem)
    return np.column_stack([forward(x[:,::s,:].reshape(len(mem),24),w)[1] for s in (1,-1)])

def picked(x,arm):
    return np.column_stack((x[:,0],np.where(arm[:,None]==0,x[:,1:3],x[:,3:])))

def play(x,y,w):
    mem = observations(np.zeros((len(x),16),dtype='u1'),x[:,:16,:3],y[:,:16])
    prob = []
    for t in range(16,T+16):
        p = scores(w,mem)
        arm = p.argmax(1).astype('u1')
        rec = observations(arm,picked(x[:,t],arm),y[:,t])
        mem = np.column_stack((mem[:,1:],rec))
        prob.append(p)
    return np.stack(prob,1)

def rule(x):
    # Begin the scored stream on A with counter zero.
    cnt = np.zeros(len(x),int)
    arm = np.zeros(len(x),dtype='u1')
    out = []
    for t in range(16,T+16):
        out.append(arm)
        votes = picked(x[:,t],arm)
        cnt = (cnt+1)*(votes.max(1)==votes.min(1))
        arm = arm ^ (cnt==8)
        cnt %= 8
    return np.stack(out,1)

def run():
    RAW.mkdir(exist_ok=True)
    with (RAW/'runtime.json').open('x') as out:
        json.dump(dict(python=platform.python_version(), numpy=np.__version__,machine=platform.machine(),
                       seeds_train=[61001,61002,61003],seeds_weights=[71001,71002,71003],
                       test=[82001,82384], bootstrap=92001),out,indent=2)
    nets = [train(rep) for rep in [1,2,3]]
    data = signals()
    save('worlds',**data)
    for world in WORLDS:
        x = data[world]
        swap = (np.arange(T) >= data['u'][:,None]) & (np.arange(T) < data['v'][:,None])
        ctrl = dict(fixed=np.zeros((N,T),'u1'),calendar=np.tile(np.arange(T)%5==4,(N,1)).astype('u1'),
                    rule=rule(x),oracle=swap.astype('u1') if world!='stable' else np.zeros((N,T),'u1'))
        save(world,**ctrl)
        for rep,w in enumerate(nets,1):
            p = play(x,data['y'],w)
            act = p.argmax(2).astype('u1')
            # Exact dictionary compression of score pairs.
            pairs,code = np.unique(p.reshape(-1,2),axis=0,return_inverse=True)
            assert np.array_equal(pairs[code.reshape(N,T)],p) and np.isfinite(p).all()
            save(world+str(rep),prob=pairs,code=code.reshape(N,T).astype('u4'),net=act,
                 yoked=act[np.arange(N)^1])
    print("Completed three fits and paired evaluation. No refit.")

if __name__ == '__main__':
    run()
