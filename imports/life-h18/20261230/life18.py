"""IPVP Life-H18. Learn when to pay for a branch and when to inherit it."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-h17'/'20261230'
if not OLD.is_dir():
    OLD = HERE.parent/'life17'
if hashlib.sha256((OLD/'life17.py').read_bytes()).hexdigest() != '0e1317a093d30d6c07f05973c7d0c30b9634a29b14bf951db5c3cbcecda7f0ce':
    raise ValueError('Unexpected H17')
sys.path.insert(0,str(OLD))
import life17 as h

MODES = ('full','blank','shuffle','recent','direct','fixed','commit','plateau','alwaysT')
EXTRA = ('one','reserve')
PARTS = dict(terminal=(180901,96),prior=(181001,160),test=(181101,32),confirm=(181201,32))
CTX, EVENT = 7, 7+4+5
D = 4
u,LR = h.u,h.LR


def sample_ids(part):
    s,n = PARTS[part]
    return [(i,j) for i in range(s,s+4) for j in range(n)]


def fee(n):
    return h.fee(n)+480*(3 if n==3 else 2)*u(n)


def address(events,mode,erase=False):
    """Memory has one extra mask per row. Only completed outcomes can be read."""
    rows = np.zeros((3,EVENT+1))
    if mode=='blank' or not events:
        return rows
    m = len(events)
    rows[:m,:-1] = events
    rows[:m,-1] = 1
    if mode=='recent':
        rows[:m-1] = 0
    if mode=='shuffle':
        rows[:m,-6:-1] = np.roll(rows[:m,-6:-1],1,axis=0)
    if erase:
        j = np.flatnonzero(rows[:,CTX+2])[-1]
        rows[j,-6:-1] = 0
    return rows


def predict(w,x,mem=None):
    """Forward pass in numpy for inference workers. Last attention address is null."""
    att = np.zeros((2,4))
    if mem is not None:
        q = (x @ w['q']).reshape(2,4)
        e = mem[:,:-1]
        key = np.tanh(e @ w['k'])
        value = np.tanh(e @ w['v'])/(1+np.exp(-e @ w['g']))
        a = q @ key.T/2
        a[:,mem[:,-1]==0] = -np.inf
        a = np.exp(np.column_stack((a,np.zeros(2)))-np.maximum(a.max(1),0)[:,None])
        att = a/a.sum(1,keepdims=True)
        x = np.r_[x,(att[:,:3] @ value).ravel()]
    z = np.tanh(x @ w['a']+w['b'])
    return (z @ w['c']+w['d'])/100,att


def fit(data,prior):
    # Imported only in the parent, never required in the D0 simulation workers.
    import torch as t
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.manual_seed(189002 if prior else 189001)
    valid = data['log'][...,2]<9
    if not prior:
        valid &= data['log'][...,0]==2
    inputs = data['context' if prior else 'post'][valid]
    x = t.from_numpy(inputs)
    action = t.tensor(data['log'][...,0 if prior else 1][valid],dtype=t.long)
    y = t.from_numpy(data['reward'][valid])*100
    n,out = x.shape[1]+(8 if prior else 0),3 if prior else 2
    assert (t.bincount(action,minlength=out)>0).all()
    def weight(i,j):
        return t.nn.Parameter(t.randn(i,j,dtype=t.float64)/np.sqrt(i))
    w = dict(a=weight(n,24),b=t.nn.Parameter(t.zeros(24,dtype=t.float64)),
             c=weight(24,out),d=t.nn.Parameter(t.zeros(out,dtype=t.float64)))
    if prior:
        w.update(q=weight(CTX,8),k=weight(EVENT,4),v=weight(EVENT,4),g=weight(EVENT,1))
        memory = t.from_numpy(data['memory'][valid])
        e,mask = memory[:,:,:-1],memory[:,:, -1]
    def forward():
        z = x
        if prior:
            q = (x @ w['q']).reshape(-1,2,4)
            keys = (e @ w['k']).tanh()
            value = (e @ w['v']).tanh()*(e @ w['g']).sigmoid()
            logits = (q @ keys.transpose(1,2)/2).masked_fill(mask[:,None,:]==0,-t.inf)
            att = t.nn.functional.pad(logits,(0,1)).softmax(-1)
            z = t.cat([x,(att[:,:,:3] @ value).flatten(1)],dim=1)
        return (z @ w['a']+w['b']).tanh() @ w['c']+w['d']
    opt = t.optim.AdamW(w.values(),lr=.025,weight_decay=.01)
    trace = []
    for _ in range(160):
        opt.zero_grad()
        score = forward()
        loss = ((score[t.arange(len(y)),action]-y)**2).mean()
        trace.append(loss.item())
        loss.backward()
        opt.step()
    model = {k:v.detach().numpy().copy() for k,v in w.items()}
    oracle = forward().detach().numpy()/100
    for i,xi in enumerate(inputs):
        actual,_ = predict(model,xi,memory[i].numpy() if prior else None)
        np.testing.assert_allclose(oracle[i],actual,atol=1e-12,rtol=1e-12)
    return model,np.array(trace)


class Env(h.World):
    def __init__(self,ids,exam):
        self.ids = ids
        self.exam_enabled = exam
        self.law = np.array([[0,0,1,1],[0,1,1,0]])[self.rng(0,1).integers(2)] ^ int(self.rng(0,2).integers(2))
        self.warm = (12,160)[(ids[1]//2)%2]
        self.start = h.d0.RNN.new(3+3*(ids[1]%2),self.rng(0,0))
        for j in range(self.warm):
            self.start.train(self.block(0,100+j,40,0),LR)
        self.sample = lru_cache(None)(self.sample)
        self.trials,self.continuations = {},{}

    def observe(self,net,t,progress):
        data,old = self.sample(t,11,24),self.sample(t,12,16,True)
        key,_ = h.measure(net,data,old)
        return np.r_[key,10*progress,float(t>0)]

    def probe(self,net,t):
        cache = (t,h.pack(net).tobytes())
        if cache not in self.trials:
            copies = self.branch(net,t,0),self.branch(net,t,1)
            batch = self.sample(t,50,16)
            check,old = self.sample(t,51,24),self.sample(t,52,16,True)
            values = [net.loss(check)]
            bill = h.d0.forecast_macs(net,check)
            for copy,count in zip(copies,(5 if net.n==3 else 4,2)):
                bill += sum(copy.train(batch,LR) for _ in range(count))
                bill += h.d0.forecast_macs(copy,check)+h.d0.forecast_macs(copy,old)
                values += [copy.loss(check),copy.loss(old)]
            assert fee(net.n)==bill and cache[1]==h.pack(net).tobytes()
            self.trials[cache] = copies,np.array(values)
        return self.trials[cache]

    def deploy(self,net,t,paid,act,charge):
        cache = t,h.pack(net).tobytes(),paid,act,charge
        if cache not in self.continuations:
            assert net.n<9 or (not paid and not act)
            m = deepcopy(self.probe(net,t)[0][act]) if paid else self.branch(net,t,act)
            ledger,feedback = [],[]
            for j in range(4):
                cost = (fee(net.n)*paid+charge) if not j else 0
                used,steps = h.work(m,self.sample(t,300+j,40),cost,0)
                c,o = m.loss(self.sample(t,11,24)),m.loss(self.sample(t,12,16,True))
                feedback.append([c,o,used+cost,steps])
                if self.exam_enabled:
                    ledger.append([m.loss(self.sample(t,400+j,96)),m.loss(self.sample(t,500+j,96,True)),used+cost,steps])
            self.continuations[cache] = m,np.array(feedback),np.array(ledger)
        return self.continuations[cache]


def post_context(x,trial):
    _,fc,fo,gc,go = trial
    return np.r_[x,10*trial,100*(fc-gc),100*(fo-go)]


def choose(env,net,t,x,mem,mode,models,spent):
    terminal,prior = models
    q,att = predict(prior,x,mem) if prior else (np.zeros(3),np.zeros((2,4)))
    prefer = int(q[:2].argmax())
    if net.n==9 or mode=='fixed':
        route = 0
    elif mode=='collect':
        route = int(env.rng(t,80).integers(3))
    elif mode=='plateau':
        route = int(t>0 and x[5]<.01)
    elif mode=='alwaysT':
        route = 2
    elif mode=='direct' or (mode in EXTRA and (spent or (mode=='reserve' and t<2))):
        route = prefer
    else:
        route = int(q.argmax())
    act = route
    trial,post_score = np.zeros(5),np.zeros(2)
    if route==2:
        _,trial = env.probe(net,t)
        if terminal:
            post_score,_ = predict(terminal,post_context(x,trial))
            act = prefer if mode=='commit' else int(post_score.argmax())
        else:
            act = int(env.rng(t,81).integers(2))
    return route,act,prefer,q,att,trial,post_score

def path(env,mode,models):
    events,states,records = [],[],[]
    net,progress,spent = env.start,0.,False
    charge = 0 if mode=='fixed' else 12000
    for t in range(D):
        x = env.observe(net,t,progress)
        mem = address(events,mode)
        route,act,prefer,q,att,trial,after = choose(env,net,t,x,mem,mode,models,spent)
        if mode=='full':
            states.append((net,x,events.copy()))
        paid = route==2
        spent |= paid
        n = net.n
        net,fb,ledger = env.deploy(net,t,paid,act,charge)
        before = .08*x[1]+.02*x[2]
        progress = before-.8*fb[-1,0]-.2*fb[-1,1]
        reward = before-h.loss(fb).mean()
        effect = [10*reward,10*progress,100*(trial[1]-trial[3]),100*(trial[2]-trial[4]),1]
        event = np.r_[x,np.eye(3)[route],act,effect]
        events.append(event)
        row = dict(log=[route,act,n,net.n,prefer,fee(n)*paid,charge,x[1]/10,x[2]/10,x[5]/10],
                   scores=q,attention=att,trial=trial,after=after,context=x,event=event,
                   feedback=fb,reward=reward,weights=h.pack(net))
        if mode=='collect':
            row.update(memory=mem,post=post_context(x,trial))
        else:
            row.update(ledger=ledger)
        records.append(row)
    return {k:np.stack([r[k] for r in records]) for k in records[0]},states


def alternatives(env,states,full,models):
    panel = np.zeros((D,2,2,4,4))
    panel_act = np.full(D,-1,int)
    local = np.zeros((D,2,4,4))
    local_action = np.zeros((D,2,2),int)
    valid = np.zeros(D,bool)
    for t,(net,x,events) in enumerate(states):
        for paid in range(1+int(net.n<9)):
            for act in range(1+int(net.n<9)):
                panel[t,paid,act] = env.deploy(net,t,paid,act,12000)[2]
        if net.n<9:
            trial = env.probe(net,t)[1]
            panel_act[t] = int(predict(models[0],post_context(x,trial))[0].argmax())
        route,act = full['log'][t,:2].astype(int)
        assert np.array_equal(panel[t,int(route==2),act],full['ledger'][t])
        if any(e[CTX+2] for e in events):
            valid[t] = True
            mem = address(events,'full',erase=True)
            a,b = choose(env,net,t,x,mem,'full',models,True)[:2]
            local[t,0],local[t,1] = full['ledger'][t],panel[t,int(a==2),b]
            local_action[t] = [[route,act],[a,b]]
    return dict(panel=panel,panel_act=panel_act,local=local,local_valid=valid,local_action=local_action)


def simulate(args):
    ids,models = args
    exam = models[1] is not None
    env = Env(ids,exam)
    common = dict(seeds=ids,warm=env.warm,law=env.law,start=h.pack(env.start))
    if not exam:
        return {**common,**path(env,'collect',models)[0]}
    full,states = path(env,'full',models)
    paths = [full]+[path(env,m,models)[0] for m in MODES[1:]]
    limited = [path(env,m,models)[0] for m in EXTRA]
    common.update(full=full['weights'],hashes=np.stack([[h.fingerprint(v) for v in p['weights']] for p in paths+limited]))
    for k in full:
        if k!='weights':
            common[k] = np.stack([p[k] for p in paths])
        if k in ('ledger','log','scores','trial','after','attention','event'):
            common['limited_'+k] = np.stack([p[k] for p in limited])
    return {**common,**alternatives(env,states,full,models)}


def analyze(data):
    cost = h.loss(data['ledger']).mean((2,3))
    tests = h.family({m:cost[:,i]-cost[:,0] for i,m in enumerate(MODES) if i})
    old = data['ledger'][:,:,:,2:,1].mean((0,2,3))
    safe = bool(old[0]<=1.05*old[MODES.index('fixed')])
    row = data['log'][:,0]
    arm,act,n = row[:,:,0],row[:,:,1],row[:,:,2]
    elig = n<9
    counts = {k:int((mask&elig).any(1).sum()) for k,mask in
              dict(F=act==0,G=act==1,probe=arm==2,skip=arm!=2).items()}
    counts['never_grow'] = int((act==0).all(1).sum())
    counts['never_probe'] = int((arm!=2).all(1).sum())
    primary = min(v for k,v in counts.items() if k!='never_probe')>=12 and all(tests[m]['passed'] for m in ('fixed','direct','plateau'))
    practical = primary and safe and all(v['passed'] for v in tests.values())
    limited = h.loss(data['limited_ledger']).mean((2,3))
    timing = {}
    for i,m in enumerate(EXTRA):
        log = data['limited_log'][:,i]
        bought = log[:,:,0]==2
        assert np.all(bought.sum(1)<=1) and (not i or not bought[:,:2].any())
        timing[m] = dict(mean=float(limited[:,i].mean()),by_time=bought.sum(0).tolist(),
                         left_at_third=int((~bought[:,:2].any(1)).sum()),can_grow_at_third=int((log[:,2,2]<9).sum()),
                         unused=int((~bought.any(1)).sum()))
    timing['one_minus_reserve'] = float((limited[:,0]-limited[:,1]).mean())
    return dict(primary=primary,practical=practical,retention=safe,counts=counts,tests=tests,
                mean_loss=dict(zip(MODES,cost.mean(0).tolist())),old=dict(zip(MODES,old.tolist())),
                timing=timing,probes_by_time=(arm==2).sum(0).tolist(),growth_by_time=(act==1).sum(0).tolist(),
                eligible_by_time=elig.sum(0).tolist())


def generate(pool,out,part,models):
    rows = list(pool.map(simulate,[(ids,models) for ids in sample_ids(part)],chunksize=2))
    data = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in data.values())
    def save(suffix,keys):
        np.savez_compressed(out/(part+suffix+'.npz'),**{k:data.pop(k) for k in keys})
    if models[1] is not None:
        save('-weights',['start','full','hashes'])
        save('-signals',['attention','trial','after','context','event','feedback','reward'])
        data.update(modes=np.array(MODES),limited_modes=np.array(EXTRA))
    else:
        save('-weights',['start','weights'])
    np.savez_compressed(out/(part+'.npz'),**data)
    print(part,len(rows),'lines',flush=True)
    return data


def main(out,workers):
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        a,loss_a = fit(generate(pool,out,'terminal',(None,None)),False)
        b,loss_b = fit(generate(pool,out,'prior',(a,None)),True)
        np.savez_compressed(out/'models.npz',**{'terminal_'+k:v for k,v in a.items()},
                            **{'prior_'+k:v for k,v in b.items()},loss_a=loss_a,loss_b=loss_b)
        result = {key:analyze(generate(pool,out,key,(a,b))) for key in ('test','confirm')}
        result.update(passed=all(r['practical'] for r in result.values()))
        h.write_json(out/'summary.json',result)
        print('Life practical pass',result['passed'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
