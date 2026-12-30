"""IPVP H19. An embedded graph of a recurrent predictor and a situated action model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-h18'/'20261230'
if not OLD.is_dir():
    OLD = HERE.parent/'life18'
if hashlib.sha256((OLD/'life18.py').read_bytes()).hexdigest()!='d2f0f67e15c97fa4c4cfa7024ba9aacab3499996a2521566f257ae71f88c1798':
    raise ValueError('Unexpected H18')
sys.path.insert(0,str(OLD))
import life18 as l
h = l.h
VAR = ('full','nodes','scalar','noworld','history','logged')
MODES = (*VAR[:-1],'direct','fixed','charged','commit','alwaysT','logged')
MOVES = ('full','blank','stale','shuffled','nod0','nograph')
ACTIONS = np.array([[0.,0.],[1,0],[-1,0],[0,1],[0,-1]])
PARTS = dict(terminal=(190901,48),prior=(191001,160),cal=(191051,32),test=(191101,32),confirm=(191201,32))


def stack(rows):
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def physics(p,v,u,law):
    if law==0:
        v = .58*v+.55*u
        return np.tanh(.55*p+.71*v),v
    v = .45*v+.75*u+.24*p[...,::-1]
    return np.tanh(1.05*p+.60*v+1.1*(p[...,::-1]*u)+.35*np.sin(4*p[...,::-1]+2*u)),v


def rotate(a,quarter):
    return a @ np.array([[[1,0],[0,1]],[[0,1],[-1,0]],[[-1,0],[0,-1]],[[0,-1],[1,0]]])[quarter]


class Env(l.Env):
    def __init__(self,ids):
        super().__init__(ids,True)
        r = self.rng(0,601)
        a = int(r.integers(4))
        b = (a+int(r.integers(1,4)))%4
        self.motor = np.array([a,a,b,b] if r.integers(2) else [a,b,b,a])
        self.cal = np.stack([self.calibration(t) for t in range(4)])

    def sample(self,t,key,count,old=False):
        x,y = super().sample(t,key,count,old)
        if not old:
            # D0 sees the command, not the physical actuation. It produces the
            # same physical training trajectories as D0's random input stream.
            x[...,2:] = rotate(x[...,2:],(-self.motor[t])%4)
        return x,y

    def step(self,t,p,v,a):
        return physics(p,v,rotate(a,self.motor[t]),self.law[t])

    def calibration(self,t):
        r = self.rng(t,610)
        p = r.uniform(-.85,.85,(12,2))
        v = r.uniform(-.6,.6,(12,2))
        a = r.uniform(-1,1,(12,2))
        return np.column_stack((p,a,self.step(t,p,v,a)[0]))

    def reset(self,net,t,act):
        m = self.branch(net,t,act)
        rows = []
        for j in range(4):
            extra = (l.fee(net.n)+12000) if j==0 else 0
            work,n = h.work(m,self.sample(t,300+j,40),extra,0)
            rows.append([m.loss(self.sample(t,400+j,96)),m.loss(self.sample(t,500+j,96,True)),work+extra,n])
        return np.array(rows)


def world_code(obs,shuffle=False):
    p,a,y = np.split(obs,3,axis=-1)
    if shuffle:
        a = np.roll(a,1,axis=0)
    d = y-p
    return np.r_[(a.T @ d/4).ravel(),(p.T @ d/4).ravel(),(d*d).mean(0),d.mean(0)]


def graph(net,batch):
    """Node features transform equivariantly under a consistent neuron permutation."""
    x,y = batch
    pred,hidden = net.forward(x)
    f = hidden[:,1:]
    grad = (pred-y) @ net.C
    node = np.column_stack([net.A,net.C.T,net.b,f.mean((0,1)),f.std((0,1)),
                            (abs(f)>.8).mean((0,1)),abs(grad).mean((0,1)),(f*grad).mean((0,1)),
                            np.ones(net.n)])
    pad = 9-net.n
    return np.pad(node,((0,pad),(0,0))),np.pad(net.B,((0,pad),(0,pad)))


def features(e,m,t,history):
    x = e.observe(m,t,history[0])
    nodes,edges = graph(m,e.sample(t,11,24))
    return dict(x=x,node=nodes,edge=edges,world=world_code(e.cal[t]),history=history)


def feedback(x,fb,route,act,trial):
    start = .08*x[1]+.02*x[2]
    return np.r_[start-.8*fb[-1,0]-.2*fb[-1,1],np.eye(3)[route],act,
                 10*(start-h.loss(fb).mean()),100*(trial[1]-trial[3]),100*(trial[2]-trial[4])]


def encode(node,edge,w,mode):
    mask = node[...,12:13]
    z = np.tanh(node[...,:12] @ w['a']+w['b'])*mask
    # Inbound and outbound messages use separate trainable matrices.
    b = edge*int(mode!='nodes')
    z = np.tanh(z @ w['self']+(b @ z) @ w['into']+
                (b.swapaxes(-1,-2) @ z) @ w['out']+w['bias'])*mask
    return (z.sum(axis=-2)/mask.sum(axis=-2))*int(mode!='scalar')


def predict(f,w,mode):
    emb = encode(f['node'],f['edge'],w,mode)
    x = np.concatenate([f['x'],f['world']*int(mode!='noworld'),f['history']*int(mode!='history'),emb],axis=-1)
    return (np.tanh(x @ w['p']+w['q']) @ w['r']+w['s'])/100-w['offset'][np.rint(f['x'][...,0]*4).astype(int)]


def ensemble(f,models,mode):
    estimates = np.stack([predict(f,w,mode) for w in models[mode]])
    return estimates,np.r_[0.,estimates.mean(0)-.5*estimates.std(0)]


def terminal(f,signal,w):
    return int(l.predict(w,l.post_context(f['x'],signal))[0].argmax())


def train_head(f,y,mode,seed,steps):
    import torch as t
    t.manual_seed(seed)
    t.use_deterministic_algorithms(True)
    t.set_num_threads(1)
    def weight(i,j):
        return t.nn.Parameter(t.randn(i,j,dtype=t.float64)/np.sqrt(i))
    def bias(j):
        return t.nn.Parameter(t.zeros(j,dtype=t.float64))
    if mode=='terminal':
        w = dict(a=weight(14,24),b=bias(24),c=weight(24,2),d=bias(2))
        x = t.from_numpy(f)
        def run():
            return (x @ w['a']+w['b']).tanh() @ w['c']+w['d']
    elif mode.startswith('motion'):
        w = dict(a=weight(f.shape[1],32),b=bias(32),c=weight(32,2),d=bias(2))
        x = t.from_numpy(f)
        def run():
            return (x @ w['a']+w['b']).tanh() @ w['c']+w['d']
    else:
        w = dict(a=weight(12,8),b=bias(8),self=weight(8,8),into=weight(8,8),
                 out=weight(8,8),bias=bias(8),p=weight(35,24),q=bias(24),r=weight(24,2),s=bias(2))
        node = t.from_numpy(f['node'])
        mask = node[:,:,12:13]
        edge = t.from_numpy(f['edge'])*int(mode!='nodes')
        x = t.from_numpy(np.column_stack([f['x'],f['world']*int(mode!='noworld'),f['history']*int(mode!='history')]))
        def run():
            z = (node[:,:,:12] @ w['a']+w['b']).tanh()*mask
            z = (z @ w['self']+(edge @ z) @ w['into']+
                 (edge.transpose(1,2) @ z) @ w['out']+w['bias']).tanh()*mask
            emb = (z.sum(1)/mask.sum(1))*int(mode!='scalar')
            v = t.cat([x,emb],dim=1)
            return (v @ w['p']+w['q']).tanh() @ w['r']+w['s']
    optim = t.optim.AdamW(w.values(),lr=.015,weight_decay=.01)
    trace = []
    target = t.from_numpy(y)
    for _ in range(steps):
        optim.zero_grad()
        loss = ((run()-target)**2).mean()
        trace.append(loss.item())
        loss.backward()
        optim.step()
    out = {k:v.detach().numpy().copy() for k,v in w.items()}
    out['trace'] = np.array(trace)
    if not (mode.startswith('motion') or mode=='terminal'):
        out['offset'] = np.zeros((4,2))
        np.testing.assert_allclose(predict(f,out,mode),run().detach().numpy()/100,rtol=1e-10,atol=1e-12)
    return out


def grid(e,m,t,reset=False):
    panel = np.zeros((2,2,4,4))
    restart = np.zeros((2,4,4))
    for paid in range(1+int(m.n<9)):
        for act in range(1+int(m.n<9)):
            panel[paid,act] = e.deploy(m,t,paid,act,12000)[2]
            if paid and reset:
                restart[act] = e.reset(m,t,act)
    return panel,restart


def d0_step(m,p,hid,command):
    z = np.tanh(np.concatenate((p,command),axis=-1) @ m.A.T+hid @ m.B.T+m.b)
    return z @ m.C.T+m.c,z


def motor_data(e,m,t):
    # A single random commanded trajectory, with no counterfactual labels.
    r = e.rng(t,641)
    p,v = r.uniform(-.85,.85,2),r.uniform(-.6,.6,2)
    last,hid = p,np.zeros(m.n)
    records = []
    for _ in range(4):
        command = ACTIONS[r.integers(5)]
        d,hid = d0_step(m,p,hid,command)
        y,v = e.step(t,p,v,command)
        records.append(np.r_[p,p-last,command,d,y])
        last,p = p,y
    return np.array(records)


def training(e,part,post):
    rows = []
    m,history = e.start,np.zeros(8)
    for t in range(4):
        f = features(e,m,t,history)
        panel,_ = grid(e,m,t)
        trial = e.probe(m,t)[1] if m.n<9 else np.zeros(5)
        route = int(e.rng(t,630).integers(3)) if m.n<9 else 0
        alt = (terminal(f,trial,post) if post else int(e.rng(t,631).integers(2))) if m.n<9 else -1
        act = alt if route==2 else route
        m,fb,_ = e.deploy(m,t,route==2,act,12000)
        history = feedback(f['x'],fb,route,act,trial if route==2 else np.zeros(5))
        row = dict(**f,panel=panel,trial=trial,route=route,act=act,panel_act=alt,feedback=fb,weights=h.pack(m))
        if part=='prior':
            row['movement'] = motor_data(e,m,t)
            row['after_node'],row['after_edge'] = graph(m,e.sample(t,11,24))
        rows.append(row)
    return stack(rows)


def targets(d,logged=False):
    ix = d['panel_act']>=0
    f = {k:d[k][ix] for k in ('node','edge','world','x','history')}
    loss = h.loss(d['panel'][ix]).mean(-1)
    aa = d['panel_act'][ix]
    costs = np.stack([loss[:,0,0],loss[:,0,1],loss[np.arange(len(aa)),1,aa]],axis=-1)
    if logged:
        # Only the realized reward supplies a label for this prior.
        routes = d['route'][ix]
        base = .08*f['x'][:,1]+.02*f['x'][:,2]
        realized = costs[np.arange(len(aa)),routes]
        costs = 3*np.eye(3)[routes]*(realized-base)[:,None]
    return f,costs[:,:1]-costs[:,1:]


def fit_prior(d,cal):
    models = {}
    for mode in VAR:
        models[mode] = []
        f,y = targets(d,mode=='logged')
        c,truth = targets(cal,mode=='logged')
        for seed in range(199011,199014):
            w = train_head(f,100*y,mode,seed,100)
            residual = predict(c,w,mode)-truth
            for n in (1,2):
                use = np.isclose(c['x'][:,0],n/4)
                assert use.any()
                w['offset'][n] = residual[use].mean(0)
            models[mode].append(w)
    return models

def motion_inputs(z,world,emb,mode):
    p,command = z[...,:2],z[...,4:6]
    world = world*int(mode!='blank')
    emb = emb*int(mode not in ('nograph','nod0'))
    effect = np.einsum('...i,...ij->...j',command,world[...,:4].reshape(*world.shape[:-1],2,2))
    broadcast = lambda x: np.broadcast_to(x,p.shape[:-1]+(x.shape[-1],))
    return np.concatenate([z[...,:6],z[...,6:8]*int(mode!='nod0'),broadcast(world),broadcast(emb),
                           effect,p[...,::-1]*effect],axis=-1)


def fit_motion(d,models):
    # Reuse the frozen first graph encoder of the structural controller.
    emb = encode(d['after_node'],d['after_edge'],models['full'][0],'full')
    data = d['movement']
    weights = {}
    for mode in ('full','blank','nod0','nograph'):
        x = motion_inputs(data,d['world'][:,:,None,:],emb[:,:,None,:],mode)
        y = data[...,8:10]-data[...,:2]
        weights[mode] = train_head(x.reshape(-1,x.shape[-1]),y.reshape(-1,2),'motion',199021,120)
    return weights


def move(e,m,t,models):
    rng = e.rng(t,711)
    start,velocity,goal = rng.uniform(-.85,.85,(4,2)),rng.uniform(-.6,.6,(4,2)),rng.uniform(-.8,.8,(4,2))
    node,edge = graph(m,e.sample(t,11,24))
    emb = encode(node,edge,models['full'][0],'full')
    rows = []
    for mode in MOVES:
        obs = e.cal[t-1 if mode=='stale' and t else t]
        code = world_code(obs,mode=='shuffled')
        w = models['motion'][mode if mode in models['motion'] else 'full']
        p,last,v,hid = start,start,velocity,np.zeros((4,m.n))
        seq = []
        for j in range(4):
            cmd = np.broadcast_to(ACTIONS,(4,5,2))
            pos = np.broadcast_to(p[:,None,:],cmd.shape)
            d,z = d0_step(m,pos,hid[:,None,:],cmd)
            x = np.concatenate([pos,pos-last[:,None,:],cmd,d],axis=-1)
            inputs = motion_inputs(x,code,emb,mode)
            pred = pos+np.tanh(inputs @ w['a']+w['b']) @ w['c']+w['d']
            pick = np.square(pred-goal[:,None,:]).sum(2).argmin(1)
            # Outcomes for all commands are revealed to the scorer only after selection.
            reality,vel = e.step(t,pos,v[:,None,:],cmd)
            ix = np.arange(4),pick
            last,p,v,hid = p,reality[ix],vel[ix],z[ix]
            seq.append(dict(forecast=pred,truth=reality,action=pick))
        rows.append({k:v.swapaxes(0,1) for k,v in stack(seq).items()})
    return dict(start=start,velocity=velocity,goal=goal,**stack(rows))


def path(e,models,mode):
    rows,states,history = [],[],np.zeros(8)
    m = e.start
    var = mode if mode in VAR else 'full'
    for t in range(4):
        n = m.n
        f = features(e,m,t,history)
        _,score = ensemble(f,models,var)
        pref = int(n<9 and score[1]>0)
        if n==9 or mode in ('fixed','charged'):
            arm = 0
        elif mode=='direct':
            arm = pref
        elif mode=='alwaysT':
            arm = 2
        else:
            arm = int(score.argmax())
        trial,act = np.zeros(5),arm
        if arm==2:
            trial = e.probe(m,t)[1]
            act = pref if mode=='commit' else terminal(f,trial,models['terminal'])
        ctrl = 12000*int(mode!='fixed')
        net,fb,ledger = e.deploy(m,t,arm==2,act,ctrl)
        x = f['x']
        log = [arm,act,n,net.n,pref,l.fee(n)*int(arm==2),ctrl,x[1]/10,x[2]/10,history[0]]
        history = feedback(x,fb,arm,act,trial)
        if mode=='full':
            states.append((m,net,f))
        rows.append(dict(log=log,ledger=ledger,scores_path=score,trial=trial,feedback=fb,
                         hashes=h.fingerprint(h.pack(net))))
        m = net
    return stack(rows),states


def simulate(args):
    ids,part,models = args
    e = Env(ids)
    data = dict(seeds=ids,start=h.pack(e.start),law=e.law,motor=e.motor,warm=e.warm,calibration=e.cal)
    if part in ('terminal','prior','cal'):
        return {**data,**training(e,part,models)}
    full,states = path(e,models,'full')
    paths = [full]+[path(e,models,mode)[0] for mode in MODES[1:]]
    rows,moves = [],[]
    for t,(m,net,f) in enumerate(states):
        predictions,scores = zip(*(ensemble(f,models,mode) for mode in VAR))
        panel,reset = grid(e,m,t,True)
        trial = e.probe(m,t)[1] if m.n<9 else np.zeros(5)
        alt = terminal(f,trial,models['terminal']) if m.n<9 else -1
        arm,act = full['log'][t,:2].astype(int)
        assert np.array_equal(panel[int(arm==2),act],full['ledger'][t])
        assert np.array_equal(scores[0],full['scores_path'][t])
        rows.append(dict(**f,full=h.pack(net),predictions=predictions,scores=scores,panel=panel,
                         reset=reset,panel_trial=trial,panel_act=alt))
        moves.append(move(e,net,t,models))
    return {**data,**stack(paths),**stack(rows),**{'move_'+k:v for k,v in stack(moves).items()}}


def analyze(data):
    costs = h.loss(data['ledger']).mean((2,3))
    tests = h.family({m:costs[:,i]-costs[:,0] for i,m in enumerate(MODES) if i})
    old = data['ledger'][:,:,:,2:,1].mean((0,2,3))
    safe = bool(old[0]<=1.05*old[MODES.index('fixed')])
    row = data['log'][:,0]
    arm,act,n = row[:,:,0],row[:,:,1],row[:,:,2]
    counts = {k:int((mask&(n<9)).any(1).sum()) for k,mask in
              dict(F=act==0,G=act==1,T=arm==2,skip=arm!=2).items()}
    primary = all(tests[m]['passed'] for m in ('nodes','scalar','noworld'))
    practical = primary and safe and min(counts.values())>=12 and all(
        tests[m]['passed'] for m in ('fixed','charged','direct','logged'))
    return dict(primary=primary,practical=practical,retention=safe,lines=counts,tests=tests,
                mean_loss=dict(zip(MODES,costs.mean(0).tolist())),old=dict(zip(MODES,old.tolist())),
                probes=int((arm==2).sum()),growth=int((act==1).sum()),eligible=int((n<9).sum()))


def generate(pool,out,part,models):
    s,n = PARTS[part]
    tasks = [((seed,j),part,models) for seed in range(s,s+4) for j in range(n)]
    d = stack(list(pool.map(simulate,tasks,chunksize=3)))
    assert all(np.isfinite(v).all() for v in d.values())
    def save(suffix,keys):
        np.savez_compressed(out/(part+suffix+'.npz'),**{k:d[k] for k in keys})
        return set(keys)
    used = save('-graph',['x','node','edge','world','history','calibration'])
    if part in ('terminal','prior','cal'):
        used |= save('-weights',['start','weights'])
        if part=='prior':
            used |= save('-body',['movement','after_node','after_edge'])
    else:
        used |= save('-weights',['start','full','hashes'])
        used |= save('-signals',['panel_trial','feedback','trial','scores_path'])
        moves = {k[5:]:v for k,v in d.items() if k.startswith('move_')}
        np.savez_compressed(out/(part+'-moves.npz'),names=np.array(MOVES),**moves)
        used.update('move_'+k for k in moves)
        d.update(modes=np.array(MODES),variants=np.array(VAR))
    save('',sorted(set(d)-used))
    print(part,len(tasks),'lines',flush=True)
    return d


def main(out,workers):
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a = generate(pool,out,'terminal',None)
        ok = a['panel_act']>=0
        x = np.stack([l.post_context(x,z) for x,z in zip(a['x'][ok],a['trial'][ok])])
        j = h.loss(a['panel'][ok][:,1]).mean(-1)
        # Predict centered utilities, sharing the common state intercept.
        post = train_head(x,100*(j.mean(1,keepdims=True)-j),'terminal',199001,140)
        d = generate(pool,out,'prior',post)
        c = generate(pool,out,'cal',post)
        models = fit_prior(d,c)
        models['terminal'] = post
        models['motion'] = fit_motion(d,models)
        packed = {f'{mode}_{i}_{k}':v for mode in VAR for i,w in enumerate(models[mode]) for k,v in w.items()}
        packed.update({'terminal_'+k:v for k,v in post.items()})
        packed.update({'motion_'+m+'_'+k:v for m,w in models['motion'].items() for k,v in w.items()})
        np.savez_compressed(out/'models.npz',**packed)
        print('models frozen',flush=True)
        result = {key:analyze(generate(pool,out,key,models)) for key in ('test','confirm')}
        result.update(passed=all(r['practical'] for r in result.values()))
        h.write_json(out/'summary.json',result)
        print('Life practical pass',result['passed'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
