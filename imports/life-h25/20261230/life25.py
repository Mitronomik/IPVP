"""Life-H25. Predict joint outcomes of checks, then act on the paid result only."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import numpy as np

T,H = 8,32
SEEDS = (250271,250272,250273)
PANELS = dict(test=(251101,1,.96,.90,.92),confirm=(251201,2,.88,.80,.82))
WORLDS = 'stableA stableB memoryA memoryB sensorA sensorB physicalA physicalB MS_A MS_B SM_A SM_B'.split()
MODES = 'full threshold repeat current archive alternate nohistory forced hold seed1 seed2 seed3'.split()
TRAJECTORY = ('alarm','sigma','loc','cue','sensor','answer','loss')
PRICE,SWITCH,INFO = .0012,.00025,.002


def setup(choice,past,prior):
    if hashlib.sha256((prior/'life22.py').read_bytes()).hexdigest()!=(
            '52862ad47f7ba000a74226041f590a4f884376b3b5c2a890400176ccac61434e'):
        raise ValueError('H22 generator changed')
    sys.path.insert(0,str(prior))
    import life22 as a
    prev,ds,old,w = a.source(choice,past)
    return a,prev,ds,w


def generate(args):
    folder,seed,i,start = args
    sys.path.insert(0,str(folder))
    import life20 as m
    if start is None:
        model = m.prev.Env((seed,i)).start
        start = m.h.pack(model)
        stream = 2115
    else:
        model = m.state(3+3*(i%2),start)
        stream = 2215
    series = [m.case(model,m.h.stream(seed,i,t,stream)) for t in range(T)]
    data = {k:np.asarray([row[k] for row in series]) for k in
            ('alarm','target','contrib','reading','effect','sigma','loss','delayed','initial','loss_gain','drift')}
    for k in ('reading','effect','loss','delayed'):
        data[k] = data[k].swapaxes(0,1)
    return dict(data,seeds=(seed,i),width=model.n,start=start)


def settings(n,rng,start):
    group = np.arange(12)[None,:,None]//2
    tick = np.arange(T)
    if start is not None:
        a = np.array([0,1,2,3,1,2])[group]
        b = np.array([0,1,2,3,2,1])[group]
        lab = np.where((tick>=start)&(tick<5),a,np.where(tick>=6,b,0))
        return np.broadcast_to(lab,(n,12,T))
    # Training segments have no fixed clock, including their healthy interlude.
    length = rng.integers(2,6,(n,12,1))
    first = rng.integers(0,3,(n,12,1))
    a = rng.integers(1,4,(n,12,1))
    b = np.where(rng.random((n,12,1))<.45,a,rng.integers(1,4,(n,12,1)))
    gap = rng.integers(0,3,(n,12,1))
    end = first+length
    return np.where(group==0,0,np.where((tick>=first)&(tick<end),a,np.where(tick>=end+gap,b,0)))


def worlds(ctx,raw,seed,start,p,r,u):
    _,prev,ds,w = ctx
    n = len(raw['width'])
    shape = n,12,T
    rng = np.random.default_rng(seed+2517)
    fault = settings(n,rng,start)
    base = np.broadcast_to(rng.integers(3,size=(n,1,T)),shape)
    other = (base+rng.integers(1,3,size=(n,1,T)))%3
    old = np.where(fault==1,other,base)
    cause = np.where((fault==1)|(fault==3),other,base)
    centre = np.where(fault==0,base,other)
    A = np.arange(12)[None,:,None]%2==0
    pm,ps = np.where(A,p,r),np.where(A,r,p)
    def draw(label,rate):
        noise = rng.random((n,1,T))>=rate
        return (label+noise*rng.integers(1,3,(n,1,T)))%3
    cue,sensor = draw(base,pm),draw(centre,ps)
    answer = np.stack([draw(centre,ps),draw(old,u),draw(cause,u)],axis=-1)
    qnode = prev.decode(ds.diagnosis,w,raw)['loc']
    assert np.all(qnode==qnode[:,:1])
    public = {k:np.broadcast_to(raw[k][:,None],shape+raw[k].shape[2:]) for k in ('alarm','sigma','target')}
    return dict(**public,seeds=raw['seeds'],width=raw['width'],fault=fault,cause=cause,old=old,
                base=base,other=other,cue=cue,sensor=sensor,answer=answer,
                loc=np.broadcast_to(qnode[:,:1],shape),
                loss=raw['loss'][np.arange(n)[:,None,None],cause,np.arange(T)])


def flat(d):
    return dict(width=np.repeat(d['width'],12),
                **{k:d[k].reshape((-1,)+d[k].shape[2:]) for k in TRAJECTORY})


def mapping(m,s):
    # First name the recalled class, then the first diagnostic if distinct.
    second = np.where(s==m,(m+1)%3,s)
    return np.stack((m,second,3-m-second),axis=-1)


def candidate(loc,label):
    return np.where(label==0,loc+1,label+6)


def body(alarm,sigma,width,loc,active):
    kind = np.where(active==0,-1,np.where(active<=6,0,active-6))
    return np.column_stack((alarm*5,np.linalg.norm(alarm,axis=1)*7,sigma*10,width/6,
                            kind[:,None]==np.arange(3),active==loc+1))


def feedback(q,m,s,b,route,active,prior,mse):
    return np.column_stack((q[:,None]==np.arange(3),m==s,b==m,b==s,route[:,None]==np.arange(4),
                            active!=prior,np.clip(25*mse,0,4)))


def sigmoid(a):
    return 1/(1+np.exp(-a))


def infer(models,hidden,x,b):
    joint,value,states = [],[],[]
    for net,h in zip(models,hidden):
        r,z,g = np.split(x@net['W']+net['b'],3,axis=-1)
        R,Z,G = np.split(h@net['U']+net['c'],3,axis=-1)
        gate = sigmoid(z+Z)
        v = gate*h+(1-gate)*np.tanh(g+sigmoid(r+R)*G)
        states.append(v)
        logits = (v@net['V']+net['e']).reshape(-1,3,36)
        prob = np.exp(logits-logits.max(axis=-1,keepdims=True))
        joint.append((prob/prob.sum(-1,keepdims=True)).reshape(-1,3,4,3,3))
        cost = np.tanh(b@net['A']+net['a'])@net['D']+net['d']
        value.append(cost.reshape(-1,3,3)/100)
    return np.stack(states),np.mean(joint,axis=0),np.mean(value,axis=0)


def options(joint,value,names,active,loc,s):
    # Axes of joint: line, question, fault, current cause, possible second answer.
    n = len(active)
    i = np.arange(n)
    proposals = candidate(loc[:,None],names)
    # Network predicts physical MSE difference relative to holding for each cause and correction.
    risk = value[i[:,None,None],names[:,:,None],names[:,None,:]]
    same = active[:,None]==proposals
    risk = np.where(same[:,None,:],0,risk+SWITCH)
    # Unnormalized expected risk for each question, prospective answer and correction.
    cost = joint.sum(2).swapaxes(2,3)@risk[:,None]
    st = (s!=names[:,0]).astype(int)
    menu = np.stack((np.zeros((n,3),int),np.broadcast_to(st[:,None],(n,3)),
                     np.broadcast_to(np.arange(3),(n,3))),axis=2)
    costs = np.take_along_axis(cost,menu[:,None,:,:],axis=3)
    best = np.minimum(costs.min(3),0).sum(2)
    by_fault = joint.sum(3)
    entropy = -(by_fault*np.log(np.maximum(1.e-30,by_fault/by_fault.sum(2,keepdims=True)))).sum((2,3))
    return best+INFO*entropy,risk


def select(mode,scores,t,m,s):
    if mode=='threshold':
        return np.where(m==s,0,2)
    fixed = dict(repeat=0,current=2,archive=1,alternate=2-t%2,hold=0)
    if mode in fixed:
        return np.full(len(m),fixed[mode],int)
    return scores.argmin(1)

def play(d,mode,models=(),training=False,seed=0):
    n = len(d['width'])
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    nets = [models[int(mode[-1])-1]] if mode.startswith('seed') else models
    hidden = np.zeros((len(nets),n,H))
    history = np.zeros((n,12))
    active = np.zeros(n,int)
    rows = []
    for t in range(T):
        if mode=='nohistory':
            hidden.fill(0.)
            history.fill(0.)
        m,s,loc = (d[k][:,t] for k in ('cue','sensor','loc'))
        names = mapping(m,s)
        x = np.column_stack((m==s,history))
        b = body(d['alarm'][:,t],d['sigma'][:,t],d['width'],loc,active)
        if nets:
            hidden,joint,values = infer(nets,hidden,x,b)
            scores,risk = options(joint,values,names,active,loc,s)
            q = select(mode,scores,t,m,s)
        else:
            assert training
            q = rng.integers(3,size=n)
            if mode!='random':
                q = select(mode,None,t,m,s)
        # A single second observation can enter the decision.
        reply = d['answer'][idx,t,q]
        offered = np.column_stack((m,s,reply))
        physical = candidate(loc[:,None],offered)
        if nets:
            code = (names==reply[:,None]).argmax(1)
            p = joint[idx,q,:,:,code]
            p = p/p.sum((1,2),keepdims=True)
            after = p.sum(2)
            verdict = after.argmax(-1)
            state = p.sum(1)
            expected = (risk*state[:,:,None]).sum(1)
            menu = (offered[:,:,None]==names[:,None,:]).argmax(2)
            cost = np.column_stack((np.zeros(n),np.take_along_axis(expected,menu,axis=1)))
            if mode=='forced':
                cost[:,0] = np.inf
            route = cost.argmin(1) if mode!='hold' else np.zeros(n,int)
        else:
            route = rng.integers(4,size=n)
        acts = np.column_stack((active,physical))
        action = acts[idx,route]
        mse = d['loss'][idx,t,action]
        J = mse+PRICE+SWITCH*(action!=active)
        row = dict(check=q,route=route,action=action,J=J)
        if training:
            row.update(x=x,b=b,prior=active)
        else:
            row['verdict'] = verdict
            if mode=='repeat':
                row['repeat_post'] = after
            if mode=='full':
                pre = joint.sum((3,4)).mean(1)
                row.update(pre=pre,post=after,state=np.take_along_axis(state,names.argsort(1),axis=1),
                           scores=scores,cost=cost)
        rows.append(row)
        history = feedback(q,m,s,reply,route,action,active,mse)
        active = action
    return {k:np.stack([r[k] for r in rows],1) for k in rows[0]}


def examples(d,raw,mode,models,seed):
    data = flat(d)
    row = play(data,mode,models,training=True,seed=seed)
    names = mapping(d['cue'],d['sensor'])
    truth = (names==d['cause'][...,None]).argmax(-1)
    response = (names[...,None,:]==d['answer'][...,None]).argmax(-1)
    target = (d['fault']*9+truth*3)[...,None]+response
    n = len(d['width'])
    i,t = np.arange(n)[:,None,None,None],np.arange(T)[None,None,:,None]
    c = np.arange(3)
    # Teacher sees costs for all three physical causes on the same initial conditions.
    hold = raw['loss'][i,c,t,row['prior'].reshape(n,12,T,1)]
    values = np.stack([raw['loss'][i,c,t,v]-hold for v in (d['loc'][...,None]+1,7,8)],axis=-1)
    sample = dict(x=row.pop('x'),b=row.pop('b'),target=target.reshape(-1,T,3),
                  delta=100*values.reshape(-1,T,9))
    return sample,row


def fit(data,seed,epochs):
    import torch as t
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.manual_seed(seed)
    x,b,y = (t.tensor(data[k],dtype=t.float32) for k in ('x','b','delta'))
    target = t.tensor(data['target'],dtype=t.long)
    memory = t.nn.GRU(x.shape[-1],H,batch_first=True)
    head = t.nn.Linear(H,108)
    cost = t.nn.Sequential(t.nn.Linear(b.shape[-1],32),t.nn.Tanh(),t.nn.Linear(32,9))
    params = [*memory.parameters(),*head.parameters(),*cost.parameters()]
    opt = t.optim.AdamW(params,lr=.008)
    history = []
    for epoch in range(epochs):
        if epoch==epochs-3:
            opt.param_groups[0]['lr'] = .002
        total = 0.
        for ix in t.randperm(len(x)).split(384):
            z = head(memory(x[ix])[0]).reshape(-1,36)
            loss = t.nn.functional.cross_entropy(z,target[ix].reshape(-1))
            loss = loss+t.nn.functional.smooth_l1_loss(cost(b[ix]),y[ix],beta=.35)
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
            total += float(loss.detach())*len(ix)
        history.append(total/len(x))
    tensors = (memory.weight_ih_l0.T,memory.weight_hh_l0.T,memory.bias_ih_l0,memory.bias_hh_l0,
               head.weight.T,head.bias,cost[0].weight.T,cost[0].bias,cost[2].weight.T,cost[2].bias)
    net = {k:v.detach().numpy().astype(float) for k,v in zip('W U b c V e A a D d'.split(),tensors,strict=True)}
    with t.no_grad():
        ref = head(memory(x[:32])[0]).reshape(32,T,3,36).softmax(-1).numpy()
        reference = cost(b[:32]).numpy()/100
    state = np.zeros((1,32,H))
    for j in range(T):
        state,f,v = infer([net],state,x[:32,j].numpy(),b[:32,j].numpy())
        np.testing.assert_allclose(f.reshape(32,3,36),ref[:,j],rtol=0,atol=2.e-5)
        np.testing.assert_allclose(v.reshape(32,9),reference[:,j],rtol=0,atol=2.e-5)
    return net,history


def pack(models,prefix):
    return {f'{prefix}{j}_{key}':v for j,net in enumerate(models) for key,v in net.items()}


def simulate(ctx,pool,items,settings):
    raw = ctx[2].diagnosis.prev.stack(list(pool.map(generate,items,chunksize=4)))
    return raw,worlds(ctx,raw,*settings)


def train(ctx,pool,out):
    a,prev,ds,w = ctx
    starts = ds.arrays(ds.H20,'diagnosis-raw')['start']
    seen = {v.tobytes() for v in starts}
    assert len(seen)==640
    items = [(ds.H20,250101+j,i,starts[160*j+i]) for j in range(4) for i in range(160)]
    data,ids = [],[]
    for block in range(10):
        params = (250601+block,None,.93,.85,.88)
        raw,d = simulate(ctx,pool,items[block*64:block*64+64],params)
        data.append((raw,d))
        ids.append(dict(seeds=d['seeds'],fault=d['fault'],base=d['base'],other=d['other']))
    log = a.join(ids)
    session = []
    for j,mode in enumerate(('random','alternate','full')):
        if j==2:
            initial,trace0 = zip(*(fit(a.join(session),seed,6) for seed in SEEDS))
            print('first fit frozen',flush=True)
        rows = []
        for b,(raw,d) in enumerate(data):
            chunk,rec = examples(d,raw,mode,initial if j==2 else (),250900+100*j+b)
            session.append(chunk)
            rows.append(rec)
        log.update({mode+'_'+k:v for k,v in a.join(rows).items()})
    np.savez_compressed(out/'train.npz',**log)
    final,trace1 = zip(*(fit(a.join(session),seed,12) for seed in SEEDS))
    np.savez_compressed(out/'models.npz',**pack(initial,'initial'),**pack(final,'m'),
                        seeds=SEEDS,trace0=trace0,trace1=trace1)
    print('final fit frozen',flush=True)
    return final,seen


def examine(d,models):
    n = len(d['width'])
    r = flat(d)
    paths = []
    for mode in MODES:
        path = play(r,mode,models)
        for key in ('pre','post','repeat_post','state','scores','cost'):
            if key in path:
                v = path.pop(key)
                d[key] = v.reshape(n,12,T,-1)
        paths.append(path)
    d.update({k:np.stack([v[k].reshape(n,12,T) for v in paths],axis=-1) for k in paths[0]})
    d.update(modes=np.array(MODES),worlds=np.array(WORLDS))


def analyze(m,d,start):
    truth = d['fault'][:,2:8]
    eligible = (np.arange(T)>=start)&(np.arange(T)!=5)
    brier = {k:((d[k][:,2:8]-np.eye(4)[truth])**2).sum(3)[:,:,eligible].mean((1,2))
             for k in ('pre','post','repeat_post')}
    acc = (d['verdict'][:,2:8]==truth[...,None])[:,:,eligible].mean((1,2))
    by = d['J'].mean((1,2))
    diff = dict(before=brier['pre']-brier['post'],repeat=brier['repeat_post']-brier['post'],
                accuracy_threshold=acc[:,0]-acc[:,1],accuracy_current=acc[:,0]-acc[:,3])
    diff.update({'J_'+MODES[j]:by[:,j]-by[:,0] for j in (1,2,3,7,6)})
    tests = m.h.family(diff)
    primary = all(r['passed'] for k,r in tests.items() if not k.startswith('J_'))
    wins = int((by[:,-3:].mean(0)<by[:,1].mean()).sum())
    def table(v):
        return dict(zip(MODES,v.mean(0).tolist(),strict=True))
    return dict(primary=primary,practical=all(r['passed'] for r in tests.values()) and wins>=2,
                tests=tests,seed_wins=wins,Brier={k:float(v.mean()) for k,v in brier.items()},
                accuracy=table(acc),J=table(by),defer=table((d['route']==0).mean((1,2))),
                buys=table((d['check']>0).sum(2).mean(1)),world_J=d['J'][...,0].mean((0,2)).tolist())


def main(choice,past,prior,out):
    out.mkdir(exist_ok=False)
    ctx = setup(choice,past,prior)
    ds = ctx[2]
    report = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        models,seen = train(ctx,pool,out)
        for part,params in PANELS.items():
            items = [(ds.H20,s,i,None) for s in range(params[0],params[0]+4) for i in range(32)]
            raw,d = simulate(ctx,pool,items,params)
            before = len(seen)
            seen.update(row.tobytes() for row in raw['start'])
            assert len(seen)==before+128
            examine(d,models)
            report[part] = analyze(ds.diagnosis,d,params[1])
            np.savez_compressed(out/(part+'.npz'),**d)
            np.savez_compressed(out/(part+'-physical.npz'),
                  **{k:raw[k] for k in ('start','initial','loss_gain','drift','contrib','reading','effect','delayed','loss')})
            print(part,'128 x 12 x 8 x 12 decisions, practical',report[part]['practical'],flush=True)
    report['passed'] = all(r['practical'] for r in report.values())
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    if len(sys.argv)!=5 or not __debug__:
        raise SystemExit('python3 -B life25.py CHOICE_DIR LIFE21_DIR LIFE22_DIR NEW_RESULTS')
    main(*[Path(p).resolve() for p in sys.argv[1:]])
