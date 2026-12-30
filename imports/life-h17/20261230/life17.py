"""IPVP Life-H17: five linked decisions with bounded growth and on-policy feedback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-02'/'20261229'
if not OLD.is_dir():
    OLD = HERE.parents[1]/'Life02'
BASE = OLD/'D-open'/'development'/'D-20261228-01'
if hashlib.sha256((BASE/'d0.py').read_bytes()).hexdigest()!='ff052b1ec3a2fe27cdda53b441ca8f4cc045558daf0c3f457d81b1750c2919b0':
    raise ValueError('Unexpected D0')
sys.path.insert(0,str(BASE))
import d0

MODES = ('full','reset','blank','shuffle','frozen','lag','direct','fixed','allT')
BUDGET,RESERVE,READ,WRITE = 810000,120000,4000,8000
PRICE,LR = 5.e-10,.06


def stream(seed,num,t,key):
    return np.random.default_rng([seed,num,t,key])


def runs(part):
    count = 128 if part=='train' else 32
    base = {'train':171001,'test':171101,'confirm':171201}[part]
    return [(s,i) for s in range(base,base+4) for i in range(count)]


def u(n):
    return n*(n+6)


def fee(n):
    return 1360*(u(n)+u(n+3))+240*u(n)


def pack(model):
    flat = np.concatenate([p.ravel() for p in model.arrays()])
    return np.pad(flat,(0,230-len(flat)))


class World:
    """Private simulator. Public decisions receive measurements, never this object."""
    def __init__(self,seed,num):
        self.ids = (seed,num)
        r = self.rng(0,1)
        law = [int(r.integers(2))]
        gap = [0]
        for n,flip in r.permutation([(1,0),(1,1),(4,0),(4,1)]):
            gap.append(n)
            law.append(law[-1]^flip)
        self.law,self.gap = np.array(law),np.array(gap)
        self.start = d0.RNN.new(3+3*(num%2),self.rng(0,0))
        for j in range(12):
            self.start.train(self.block(0,100+j,40,0),LR)

    def rng(self,t,key):
        return stream(*self.ids,t,key)

    def block(self,t,key,count,law):
        return d0.world(self.rng(t,key),count,law)

    def sample(self,t,key,count,old=False):
        return self.block(t,key,count,0 if old else self.law[t])

    def branch(self,net,t,action):
        return net.grow(3,self.rng(t,30),cap=12) if action else deepcopy(net)

    def trial(self,net,t):
        snapshot = pack(net)
        a,b = self.branch(net,t,0),self.branch(net,t,1)
        sample = self.sample(t,50,16)
        check,old = self.sample(t,51,24),self.sample(t,52,16,True)
        values = [a.loss(check)]
        bill = d0.forecast_macs(a,check)
        for copy in (a,b):
            bill += copy.train(sample,LR)+copy.train(sample,LR)
            bill += d0.forecast_macs(copy,check)+d0.forecast_macs(copy,old)
            values.extend((copy.loss(check),copy.loss(old)))
        assert bill==fee(net.n) and np.array_equal(snapshot,pack(net))
        _,fc,fo,gc,go = values
        action = int(.8*(fc-gc)+.2*(fo-go)>0)
        return (a,b),action,np.array(values)

    def gap_train(self,net,t):
        return sum(net.train(self.block(t,70+j,40,self.law[t-1]),LR)
                   for j in range(self.gap[t]))

    def exam(self,net,t):
        return net.loss(self.sample(t,20,96)),net.loss(self.sample(t,21,96,True))


def work(net,batch,charge,reserved):
    price = 1200*u(net.n)
    steps = (BUDGET-charge-reserved)//price
    assert steps>0
    used = sum(net.train(batch,LR) for _ in range(steps))
    assert used==steps*price and 0<=BUDGET-charge-reserved-used<price
    return used,steps


def measure(net,data,old):
    p,h = net.forward(data[0])
    c,o = ((p-data[1])**2).mean(),net.loss(old)
    key = np.array([net.n/12,10*c,10*o,(np.abs(h[:,1:])>.8).mean(),5*(data[1]**2).mean()])
    return key,.8*c+.2*o


def embed(x,h):
    return np.concatenate([np.ones((*x.shape[:-1],1)),x,np.tanh(x @ h)],axis=-1)


def fit(x,a,y,n,seed):
    h = np.random.default_rng(seed).normal(0,1/np.sqrt(x.shape[-1]),(x.shape[-1],32))
    features = embed(x,h)
    w = []
    for arm in range(n):
        mask = a==arm
        z,r = features[mask],y[mask]
        assert len(z)>0
        penalty = 4*np.eye(z.shape[1])
        penalty[0,0] = 0.
        w.append(np.linalg.solve(z.T @ z+penalty,z.T @ r))
    return h,np.stack(w,-1)


def learn(x,payload,arm,reward,write):
    # Only logged features, one observed route and scalar outcome per step.
    h,w = fit(x,arm,reward,3,179001)
    inputs = np.concatenate([x[:,:-1],payload[:,:-1]],axis=-1)
    target = reward[:,1:]-PRICE*WRITE*write[:,:-1]
    g,v = fit(inputs,write[:,:-1],target,2,179002)
    return dict(h=h,w=w,g=g,v=v)


class Controller:
    def __init__(self,mode,models):
        self.mode,self.models = mode,models
        self.entries = []
        self.delta = np.zeros_like(models['w']) if models is not None else None
        self.last = 0.

    @property
    def memory(self):
        return self.mode not in ('blank','fixed')

    def address(self,key,t):
        if not self.entries or not self.memory:
            return -1,-1,np.r_[key,np.zeros(10)]
        j = int(np.argmin([np.sum((key-e[1])**2) for e in self.entries]))
        k = (j+int(self.mode=='shuffle'))%len(self.entries)
        at,stored,_ = self.entries[j]
        ix,_,value = self.entries[k]
        return at,ix,np.r_[key,1.,(t-at)/4,np.linalg.norm(stored-key),value]

    def choose(self,x,n,t,rng):
        if self.models is None:
            base = scores = np.zeros(3)
        else:
            z = embed(x,self.models['h'])
            base = z @ self.models['w']
            scores = base+z @ self.delta
        if n==12 or self.mode=='fixed':
            arm = 0
        elif self.mode=='direct':
            arm = int(scores[:2].argmax())
        elif t==0 or self.mode=='allT':
            arm = 2
        elif self.models is None:
            arm = int(rng.integers(3))
        else:
            arm = int(scores.argmax())
        return arm,base,scores

    def feedback(self,t,x,arm,act,trial,reward,rng):
        payload = np.r_[np.eye(3)[arm],act,50*reward,
                        100*(trial[1]-trial[3]),100*(trial[2]-trial[4])]
        write = 0
        pred = np.zeros(2)
        if self.memory and t<4:
            if self.models is None:
                write = int(rng.integers(2))
            else:
                pred = embed(np.r_[x,payload],self.models['g']) @ self.models['v']
                write = int(pred.argmax())
            if write:
                self.entries.append((t,x[:5].copy(),payload.copy()))
        used = 0.
        if self.models is not None and self.mode not in ('frozen','fixed'):
            z = embed(x,self.models['h'])
            used = reward if self.mode!='lag' else self.last
            err = used-z @ (self.models['w'][:,arm]+self.delta[:,arm])
            self.delta[:,arm] += .35*err*z/(z @ z)
        self.last = reward
        return write,used,payload,pred


def run_path(world,mode,models):
    ctl = Controller(mode,models)
    net = deepcopy(world.start)
    fields = ('log','scores','prior','features','payload','writes','trial','weights')
    rows = {k:[] for k in fields}
    for t in range(5):
        n = net.n
        gap = world.gap_train(net,t)
        data,old = world.sample(t,11,12),world.sample(t,12,8,True)
        key,before = measure(net,data,old)
        address,value,x = ctl.address(key,t)
        arm,prior,scores = ctl.choose(x,n,t,world.rng(t,80))
        amount,trial = 0,np.zeros(5)
        if arm==2:
            pair,act,trial = world.trial(net,t)
            amount = fee(n)
            net = pair[act] if mode!='reset' else world.branch(net,t,act)
        else:
            act = arm
            net = world.branch(net,t,act)
        work_mac,steps = work(net,world.sample(t,10,40),amount,(READ+WRITE)*int(ctl.memory))
        after = .8*net.loss(data)+.2*net.loss(old)
        read = READ*int(address>=0)
        bill = RESERVE+gap+read+amount+work_mac
        reward = before-after-PRICE*bill
        write,used,payload,pred = ctl.feedback(t,x,arm,act,trial,reward,world.rng(t,81))
        bill += WRITE*write
        assert bill<=BUDGET+RESERVE+gap
        # The training corpus never evaluates an exam or an unchosen continuation.
        current,previous = world.exam(net,t) if models is not None else (np.nan,np.nan)
        event = [n,net.n,arm,act,write,address,value,reward,used,current,previous,bill,steps,
                 amount,gap,read+WRITE*write]
        for name,val in zip(fields,[event,scores,prior,x,payload,pred,trial,pack(net)],strict=True):
            rows[name].append(val)
    result = {k:np.stack(z) for k,z in rows.items()}
    if models is None:
        result['events'] = np.delete(result.pop('log'),[9,10],axis=-1)
        for key in ('scores','prior','writes'):
            del result[key]
    return result


def first_panel(world):
    base = world.start
    copies,_,_ = world.trial(base,0)
    results = np.zeros((3,2,4,4))
    for plan in range(3):
        for act in range(2):
            net = deepcopy(copies[act]) if plan==2 else world.branch(base,0,act)
            for t in range(4):
                charge = fee(base.n) if plan and t==0 else 0
                memory = READ+WRITE if t==0 else 0
                clock = 0 if t==0 else 10+t
                law = world.law[0]
                mac,steps = work(net,world.block(clock,10,40,law),charge,memory)
                results[plan,act,t] = [net.loss(world.block(clock,20,96,law)),
                          net.loss(world.block(clock,21,96,0)),RESERVE+charge+memory+mac,steps]
    return results

def loss(y):
    return .8*y[...,0]+.2*y[...,1]+PRICE*y[...,2]


def family(diffs):
    table = {}
    for key,v in diffs.items():
        assert v.shape==(128,) and np.isfinite(v).all()
        m,se = v.mean(),v.std(ddof=1)/np.sqrt(128)
        half = student.ppf(.975,127)*se
        p = float(2*student.sf(abs(m)/se,127)) if se else float(m==0)
        table[key] = dict(mean=m,low=m-half,high=m+half,p=p,series=v.reshape(4,32).mean(1).tolist(),
                          positive=int((v>0).sum()))
    last = 0.
    for i,r in enumerate(sorted(table.values(),key=lambda z:z['p'])):
        last = max(last,min(1.,(len(table)-i)*r['p']))
        r.update(holm=last,passed=bool(last<=.05 and r['low']>0 and
                                      sum(v>0 for v in r['series'])>=3))
    return table


def analyze(d):
    log = d['log']
    row = log[:,0]
    free = row[:,1:,0]<12
    def count(mask):
        return int(mask.sum())
    counts = dict(probe=count(free&(row[:,1:,2]==2)),direct=count(free&(row[:,1:,2]!=2)),
                  growth=count(free&(row[:,1:,3]==1)),hold=count(free&(row[:,1:,3]==0)),
                  write=count(row[:,:4,4]==1),skip=count(row[:,:4,4]==0),
                  read=count(row[:,:,5]>=0),altered=count(log[:,3,:,5]!=log[:,3,:,6]),
                  changed=count(free&(log[:,4,1:,0]<12)&(row[:,1:,2]!=log[:,4,1:,2])))
    write_ok = min(counts[k] for k in ('write','skip','read'))>=24 and counts['altered']>=12
    cover = (write_ok and min(counts['probe'],counts['direct'])>=24 and
             min(counts['growth'],counts['hold'])>=12)
    cost = loss(log[:,:,:,9:12]).mean(2)
    diff = {name:cost[:,i]-cost[:,0] for i,name in enumerate(MODES) if i}
    core = {k:diff[k] for k in MODES[1:6]}
    main = family(core)
    controls = family({k:diff[k] for k in MODES[6:]})
    old = log[:,:,3:,10].mean((0,2))
    safe = bool(old[0]<=1.05*old[7])
    idx = np.arange(len(log))
    act = row[:,0,3].astype(int)
    matched = d['first'][idx,:,act]
    c = loss(matched).mean(-1)
    old_pair = matched[:,:,2:,1].mean((0,2))
    specific = family({**core,'carry':c[:,1]-c[:,2]})
    flags = {k:r['passed'] for k,r in specific.items()}
    eligible = dict(carry=bool(flags['carry'] and old_pair[2]<=1.05*old_pair[1]),
                    memory=bool(flags['blank'] and flags['shuffle'] and write_ok),
                    online=bool(flags['frozen'] and flags['lag'] and counts['changed']>=12))
    primary = bool(cover and all(r['passed'] for r in main.values()))
    return dict(primary=primary,practical=bool(primary and safe and all(r['passed'] for r in controls.values())),
                coverage=cover,counts=counts,main=main,controls=controls,specific=specific,eligible=eligible,
                mean_loss=dict(zip(MODES,cost.mean(0).tolist())),old=dict(zip(MODES,old.tolist())),
                retention=safe,paired_loss=c.mean(0).tolist(),paired_old=old_pair.tolist())


def eligibility(screen,confirm):
    keys = ('carry','memory','online')
    flags = {k:all(x['eligible'][k] for x in (screen,confirm)) for k in keys}
    return dict(**flags,autonomous=all(flags.values()) and screen['practical'] and confirm['practical'])


def fingerprint(vector):
    return np.frombuffer(hashlib.sha256(vector.tobytes()).digest(),dtype=np.uint8)


def simulate(args):
    ids,models = args
    w = World(*ids)
    data = dict(seeds=np.array(ids),gap=w.gap,law=w.law,start=pack(w.start))
    if models is None:
        return {**data,**run_path(w,'collect',None)}
    paths = [run_path(w,m,models) for m in MODES]
    data['hashes'] = np.stack([[fingerprint(x) for x in p['weights']] for p in paths])
    data['full'] = paths[0]['weights']
    for k in paths[0]:
        if k!='weights':
            data[k] = np.stack([p[k] for p in paths])
    data['first'] = first_panel(w)
    return data


def write_json(path,x):
    path.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')


def generate(pool,out,part,models):
    rows = list(pool.map(simulate,[(ids,models) for ids in runs(part)],chunksize=2))
    d = {k:np.stack([r[k] for r in rows]) for k in rows[0]}
    assert all(np.isfinite(v).all() for v in d.values())
    def send(suffix,keys):
        np.savez_compressed(out/(part+suffix+'.npz'),**{k:d.pop(k) for k in keys})
    if part=='train':
        send('-weights',['start','weights'])
    else:
        send('-weights',['start','full','hashes'])
        send('-signals',['features','payload','writes','trial'])
    np.savez_compressed(out/(part+'.npz'),**d)
    print(part,len(rows),'lines',flush=True)
    return d


def main(out,workers):
    out.mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        train = generate(pool,out,'train',None)
        events = train['events']
        models = learn(train['features'],train['payload'],events[...,2],events[...,7],events[...,4])
        np.savez_compressed(out/'models.npz',**models)
        one = analyze(generate(pool,out,'test',models))
        write_json(out/'summary.json',one)
        two = analyze(generate(pool,out,'confirm',models))
        write_json(out/'confirmation.json',two)
        verdict = eligibility(one,two)
        write_json(out/'eligibility.json',verdict)
        print('Eligible before checks',verdict,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
