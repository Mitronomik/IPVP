"""IPVP Life-H20: matched-alarm diagnosis of a unit, an actuator or external drift."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-h19'/'20261230'
if not OLD.is_dir():
    OLD = HERE.parent/'life19'
if hashlib.sha256((OLD/'life19.py').read_bytes()).hexdigest()!='005ad278f9249aab2edc192c9a027907bd9ada8bfb16bd458802c771d34fbca5':
    raise ValueError('Unexpected H19')
sys.path.insert(0,str(OLD))
import life19 as prev
h = prev.h
MODES = ('full','blind','nomap','shuffle','nohistory','stale')
PARTS = dict(diagnosis=(200901,160),routing=(201001,48),test=(201101,32),confirm=(201201,32))
ARCHIVE = dict(diagnosis=('prior','07bba13a6cd8061e341050be28c059d9d8934be99a7cfd5733feaf3a1094efa8'),
               routing=('terminal','fea57a5bbea70d5b0110a38d75b7f86834190ca118d81dd64178097b5192bd72'))
FEE = .00025
TAU = .60
RAW = ('start','initial','drift','loss_gain','diag','noise','check','audit_noise','observed_alarm')


def state(n,packed):
    net = h.d0.RNN.new(n,np.random.default_rng(42))
    start = 0
    for v in net.arrays():
        v[:] = packed[start:start+v.size].reshape(v.shape)
        start += v.size
    np.testing.assert_array_equal(h.pack(net),packed)
    return net


def inputs(r,size):
    return np.column_stack((r.uniform(-.75,.75,(size,2)),r.uniform(-.5,.5,(size,2)),
                            r.uniform(-1,1,(size,2))))


def signal(m,x):
    return np.tanh(x @ m.A.T+m.b)


def channel(z,drift,axis,cause):
    """The implemented actuator change precedes the velocity update."""
    p,v,u = np.split(z,3,axis=-1)
    if cause==1:
        u = u+(u @ axis)[...,None]*drift/(.71*.55)
    y,_ = prev.physics(p,v,u,0)
    if cause==2:
        y = np.tanh(np.arctanh(y)+drift)
    return y


def predict_position(m,z,cause,idx,gain):
    hidden = signal(m,np.concatenate((z[...,:2],z[...,4:]),axis=-1))
    if cause==0:
        hidden[...,idx] *= 1-gain
    return hidden @ m.C.T+m.c


def diagnose(m,x,idx,gain,cause):
    """Actually silence one unit at a time on disposable hidden states."""
    a = signal(m,x)
    if cause==0:
        a[:,idx] *= 1-gain
    y = a @ m.C.T+m.c
    effect = np.zeros((6,2))
    for j in range(m.n):
        b = a.copy()
        b[:,j] = 0
        effect[j] = (y-(b @ m.C.T+m.c)).mean(0)
    return y.mean(0),effect


def case(m,r):
    z = inputs(r,1)[0]
    axis = prev.ACTIONS[int(r.integers(1,5))]
    z[4:] = axis
    p0 = channel(z,None,axis,-1)
    model0 = predict_position(m,z,-1,0,0.)
    contrib = np.zeros((6,2))
    contrib[:m.n] = signal(m,np.r_[z[:2],axis])[:,None]*m.C.T
    size = np.linalg.norm(contrib,axis=-1)
    idx = int(r.choice(np.flatnonzero(size>=.5*size.max())))
    gain = min(r.uniform(.55,1.),.24/size[idx],.9*((1-abs(p0))/np.maximum(abs(contrib[idx]),1e-12)).min())
    alarm = gain*contrib[idx]
    drift = np.arctanh(p0+alarm)-np.arctanh(p0)
    diag = np.tile(np.r_[z[:2],axis],(4,1))
    diag[:,:2] += r.normal(0,.15,(4,2))
    check = inputs(r,32)
    sigma = r.choice([.004,.025,.085],size=3)
    tariff = np.r_[0.,r.choice([.00008,.0006,.002,.009],size=3)]
    noise = r.normal(size=(6,2))*sigma[0]
    noise[m.n:] = 0.
    common = r.normal(size=(3,2))*sigma[:,None]
    audit_noise = r.normal(0,.025,2)
    ref,base = diagnose(m,diag,idx,gain,-1)
    response,measured,effects,loss,delayed = [],[],[],[],[]
    reverse,quiet = z.copy(),z.copy()
    reverse[4:],quiet[4:] = -axis,0.
    for cause in range(3):
        y = channel(z,drift,axis,cause)
        new = predict_position(m,z,cause,idx,gain)
        measured.append(y-new-(p0-model0))
        avg,ablate = diagnose(m,diag,idx,gain,cause)
        effects.append(ablate-base+noise)
        ext = np.array([channel(a,drift,axis,cause)-channel(a,None,axis,-1) for a in (reverse,quiet)])
        response.append(np.vstack([avg-ref,ext])+common)
        delayed.append(ext[0]+audit_noise)
        truth = channel(check,drift,axis,cause)
        pred = predict_position(m,check,cause,idx,gain)
        x = np.full(9,np.mean((truth-pred)**2))
        if cause==0:
            x[idx+1] = np.mean((truth-predict_position(m,check,-1,idx,gain))**2)
        x[7] = np.mean((channel(check,drift,axis,0 if cause==1 else cause)-pred)**2)
        x[8] = np.mean((truth-(pred+alarm))**2)
        loss.append(x)
    np.testing.assert_allclose(measured,np.tile(alarm,(3,1)),rtol=0,atol=2e-15)
    return dict(initial=z,alarm=alarm,observed_alarm=measured,loss_gain=gain,drift=drift,target=idx,
                contrib=contrib,diag=diag,noise=noise,effect=effects,check=check,
                loss=loss,reading=response,sigma=sigma,tariff=tariff,audit_noise=audit_noise,delayed=delayed)


def line(args):
    ids,packed,transition = args
    n = 3+3*(ids[1]%2)
    m = prev.Env(ids).start if packed is None else state(n,packed)
    r = h.stream(*ids,0,800)
    a = int(r.integers(3))
    b = (a+int(r.integers(1,3)))%3
    c = [a,b,3-a-b][transition]
    causes = (np.array([a,a,b,c])+np.arange(3)[:,None])%3
    d = prev.stack([case(m,h.stream(*ids,t,801)) for t in range(4)])
    for key in ('loss','effect','reading','delayed','observed_alarm'):
        d[key] = d[key][np.arange(4)[None,:],causes]
    return dict(seeds=ids,start=h.pack(m),width=n,cause=causes,**d)


def generate(pool,part):
    seed,n = PARTS[part]
    starts = [None]*(4*n)
    if part in ARCHIVE:
        name,digest = ARCHIVE[part]
        file = OLD/'results'/(name+'-weights.npz')
        if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('unexpected archived D0 models')
        starts = np.load(file,allow_pickle=False)['start']
        assert starts.shape==(4*n,230)
    args = []
    for s in range(seed,seed+4):
        k = n*3//8
        j = n*5//16
        transitions = h.stream(s,0,0,810).permutation([0]*k+[1]*j+[2]*(n-k-j))
        for i in range(n):
            args.append(((s,i),starts[len(args)],transitions[i]))
    d = prev.stack(list(pool.map(line,args,chunksize=4)))
    print(part,len(args),'lines',flush=True)
    return d


def broad(a):
    return np.repeat(a[:,None],3,axis=1)


def pack_context(d):
    # Pre-purchase: no current response, secret label, unit address, or clock.
    alarm = broad(d['alarm'])
    norm = np.linalg.norm(alarm,axis=-1,keepdims=True)
    proj = (d['delayed']*alarm).sum(-1,keepdims=True)/(norm**2+.0004)
    past = np.zeros((*alarm.shape[:-1],2))
    past[:,:,1:,0] = 1
    past[:,:,1:,1:] = np.clip(proj[:,:,:-1],-3,3)
    n = np.broadcast_to(d['width'][:,None,None,None],norm.shape)
    shared = np.concatenate([norm*8,alarm*5,broad(d['sigma'])*10,n/6],axis=-1)
    return np.concatenate([shared,past],axis=-1)


def measurements(d,q,nohistory=False,nomap=False):
    x = pack_context(d)
    if nohistory:
        x[...,-2:] = 0
    if q==0:
        return x
    a = broad(d['alarm'])
    y = d['reading'][...,q-1,:]
    project = (y*a).sum(-1)/((a*a).sum(-1)+.0001)
    parts = [x, np.stack((project.clip(-4,4),np.linalg.norm(y,axis=-1)*8),axis=-1)]
    if q==1 and not nomap:
        z = np.linalg.norm(d['effect'],axis=-1)
        parts.append(np.stack([z.max(-1),z.sum(-1)],axis=-1)*8)
    return np.concatenate(parts,axis=-1)


def node_input(d,mode):
    a = broad(d['alarm'])[...,None,:]
    c = broad(d['contrib'])
    valid = np.arange(6)<d['width'][:,None,None,None]
    dot = (a*c).sum(-1)
    size = np.linalg.norm(c,axis=-1)
    norm = np.linalg.norm(a,axis=-1)
    items = [size*5,dot/(size*norm+1e-7),np.linalg.norm(c-a,axis=-1)*5]
    if mode!='nomap':
        ef = d['effect']
        if mode=='shuffle':
            idx = (np.arange(6)[None,:]-1)%d['width'][:,None]
            ef = np.take_along_axis(ef,idx[:,None,None,:,None],axis=3)*valid[...,None]
        items += [np.linalg.norm(ef,axis=-1)*10,np.linalg.norm(ef+a,axis=-1)*10]
    return np.stack(items,axis=-1),valid


def fit(x,y,task,seed,valid=None):
    import torch as t
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.manual_seed(seed)
    n = x.shape[-1]
    k = dict(node=1,cls=3,value=3)[task]
    def param(i,j):
        return t.nn.Parameter(t.randn(i,j,dtype=t.float64)/np.sqrt(i))
    w = dict(a=param(n,16),b=t.nn.Parameter(t.zeros(16,dtype=t.float64)),
             c=param(16,k),e=t.nn.Parameter(t.zeros(k,dtype=t.float64)))
    optimizer = t.optim.AdamW(w.values(),lr=.025,weight_decay=.01)
    x,y = t.from_numpy(x),t.from_numpy(y)
    if task=='node':
        mask = t.from_numpy(valid)
    losses = []
    for _ in range(120):
        optimizer.zero_grad()
        score = (x @ w['a']+w['b']).tanh() @ w['c']+w['e']
        if task=='node':
            score = score.squeeze(-1).masked_fill(~mask,-t.inf)
        if task=='value':
            loss = ((score-y)**2).mean()
        else:
            loss = t.nn.functional.cross_entropy(score.reshape(-1,k if task=='cls' else 6),y.reshape(-1))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return dict(**{k:v.detach().numpy().copy() for k,v in w.items()},trace=np.array(losses))


def forward(w,x):
    return np.tanh(x @ w['a']+w['b']) @ w['c']+w['e']


def train(d):
    weights = {}
    for q in range(4):
        for label in ('full','nohistory','nomap') if q==1 else ('full','nohistory'):
            x = measurements(d,q,label=='nohistory',label=='nomap')
            weights[label+str(q)] = fit(x,d['cause'],'cls',209000+q)
    for mode in ('full','nomap'):
        x,valid = node_input(d,mode)
        keep = d['cause']==0
        weights['node_'+mode] = fit(x[keep],broad(d['target'])[keep],'node',209004,
                                     np.broadcast_to(valid,keep.shape+(6,))[keep].copy())
    return weights

def repair(prob,node):
    label = prob.argmax(-1)
    return np.where(prob.max(-1)<TAU,0,np.where(label==0,node+1,label+6)).astype(int)


def heads(d,w):
    loc = {}
    for mode in ('full','nomap','shuffle'):
        x,valid = node_input(d,mode)
        logits = forward(w['node_nomap' if mode=='nomap' else 'node_full'],x)[...,0]
        loc[mode] = np.where(valid,logits,-np.inf).argmax(-1)
    prob = {}
    for mode in ('full','nohistory'):
        prob[mode] = np.stack([softmax(forward(w[mode+str(q)],measurements(d,q,mode=='nohistory')),
                                      axis=-1) for q in range(4)],axis=-2)
    no = softmax(forward(w['nomap1'],measurements(d,1,nomap=True)),axis=-1)
    qprob = prob['full']
    qnode = np.stack([loc['full'] if q==1 else loc['nomap'] for q in range(4)],axis=-1)
    dnode = np.stack(list(loc.values()),axis=-1)
    dprob = np.stack([qprob[...,1,:],no,qprob[...,1,:]],axis=-2)
    return dict(qprob=qprob,qnode=qnode,qaction=repair(qprob,qnode),
                dprob=dprob,dnode=dnode,daction=repair(dprob,dnode),forget=prob['nohistory'])


def select(a,index):
    return np.take_along_axis(a,index[...,None],axis=-1)[...,0]


def fit_value(d,w):
    a = heads(d,w)['qaction']
    cost = np.take_along_axis(d['loss'],a,axis=-1)+FEE*(a!=0)
    return fit(pack_context(d),100*(cost[...,1:]-cost[...,:1]),'value',209005)


def previous(a):
    return np.concatenate([a[:,:,:1],a[:,:,:-1]],axis=2)


def deploy(d,w):
    # Score the plans purely from pre-test information, before reading any probe.
    delta = forward(w['value'],pack_context(d))/100
    scores = broad(d['tariff'])+np.concatenate([np.zeros_like(delta[...,:1]),delta],axis=-1)
    q = scores.argmin(-1)
    bank = heads(d,w)
    ix = (*np.indices(q.shape),q)
    base = bank['qprob'][ix]
    loc = bank['qnode'][ix]
    probs = [base,bank['qprob'][...,0,:]]
    nodes = [loc,bank['qnode'][...,0]]
    for j in (1,2):
        probs.append(np.where((q==1)[...,None],bank['dprob'][...,j,:],base))
        nodes.append(np.where(q==1,bank['dnode'][...,j],loc))
    probs.extend([bank['forget'][ix],previous(base)])
    nodes.extend([loc,previous(loc)])
    prob,node = np.stack(probs,axis=-2),np.stack(nodes,axis=-1)
    route = np.repeat(q[...,None],len(MODES),axis=-1)
    route[...,1] = 0
    a = broad(d['alarm'])
    ratio = (a*d['reading'][...,1,:]).sum(-1)/np.maximum((a*a).sum(-1),1.e-24)
    biggest = np.linalg.norm(d['contrib'],axis=-1).argmax(-1)
    rule = np.where(ratio<-.5,7,np.where(ratio>.5,8,1+broad(biggest)))
    return dict(**bank,prob=prob,node=node,route=route,action=repair(prob,node),
                scores=scores,rule=rule,modes=np.array(MODES))


def analyze(d):
    y = d['cause']
    pred = d['prob'].argmax(-1)
    cost = (np.take_along_axis(d['loss'],d['action'],axis=-1)+FEE*(d['action']!=0)+
            np.take_along_axis(broad(d['tariff']),d['route'],axis=-1))
    outcome = select(d['loss'],d['rule'])+FEE+broad(d['tariff'])[...,2]
    base = d['loss'][...,0]
    acc = (pred==y[...,None]).mean((1,2))
    value = cost.mean((1,2))
    tests = h.family(dict(chance=acc[:,0]-1/3,blind=acc[:,0]-acc[:,1],
                          passive=base.mean((1,2))-value[:,0],skip=value[:,1]-value[:,0],
                          simple=outcome.mean((1,2))-value[:,0],nomap=value[:,2]-value[:,0]))
    label = pred[...,0]
    action = d['action'][...,0]
    applied = action>0
    right = action==np.where(y==0,1+broad(d['target']),y+6)
    group = {}
    for j,k in enumerate(('self','motor','world')):
        mask = y==j
        group[k] = dict(recall=float((label[mask]==j).mean()),count=int(mask.sum()),
            correct_action=int(right[mask].sum()),decline=int((~applied[mask]).sum()),
            gain=float((base-cost[...,0])[mask].mean()),
            confidence=float(d['prob'][...,0,:].max(-1)[mask].mean()))
    main = all(tests[k]['passed'] for k in ('chance','blind','passive','skip'))
    practical = all(v['passed'] for v in tests.values()) and all(
        v['recall']>=.6 and v['gain']>0 for v in group.values())
    return dict(primary=main,practical=practical,tests=tests,by_cause=group,
                confusion=(np.eye(3,dtype=int)[y.ravel()].T @ np.eye(3,dtype=int)[label.ravel()]).tolist(),
                accuracy=dict(zip(MODES,acc.mean(0).tolist())),cost=dict(zip(MODES,value.mean(0).tolist())),
                passive=float(base.mean()),rule=float(outcome.mean()),correct=int(right.sum()),
                decline=int((~applied).sum()),improved=int((cost[...,0]<base).sum()),
                worse=int((cost[...,0]>base).sum()),route=np.bincount(d['route'][...,0].ravel(),minlength=4).tolist())


def archive(root,name,d):
    for k,v in d.items():
        if v.dtype.kind!='U':
            assert np.isfinite(v).all(),k
    raw = set(RAW)
    if name in ARCHIVE:
        # Keep the largest independent evidence blocks below the single-blob transport limit.
        for key in ('initial','check'):
            np.savez_compressed(root/(name+'-'+key+'.npz'),**{key:d[key]})
        raw -= {'initial','check'}
    np.savez_compressed(root/(name+'-raw.npz'),**{k:d[k] for k in sorted(raw)})
    np.savez_compressed(root/(name+'.npz'),**{k:v for k,v in d.items() if k not in RAW})


def main(out,workers):
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a = generate(pool,'diagnosis')
        archive(out,'diagnosis',a)
        weights = train(a)
        b = generate(pool,'routing')
        archive(out,'routing',b)
        weights['value'] = fit_value(b,weights)
        np.savez_compressed(out/'models.npz',**{k+'_'+p:v for k,z in weights.items() for p,v in z.items()})
        print('heads and scheduler frozen',flush=True)
        s = {}
        for name in ('test','confirm'):
            d = generate(pool,name)
            result = deploy(d,weights)
            d.update(result)
            archive(out,name,d)
            s[name] = analyze(d)
        s['passed'] = all(r['practical'] for r in s.values())
        h.write_json(out/'summary.json',s)
        print('Life practical pass',s['passed'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
