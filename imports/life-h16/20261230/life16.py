"""Life-H16. Probe the proposed growth on demand; keep exams out of the controller."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/'life-h15'/'20261230'
if not OLD.is_dir():
    OLD = HERE.parent/'life15'
if hashlib.sha256((OLD/'life15.py').read_bytes()).hexdigest()!='5cf6e08214a9483235e59de0df293bc35c59df108097f3de3035c26143dea2ce':
    raise ValueError('H15 loader changed')
sys.path.insert(0,str(OLD))
import life15 as h
life,d0 = h.life,h.d0
SEQ = ('0000','0100','1000','0011','1111','1110','0101','1001')
STATES = ('0','A','T','AT','TT')
RESERVE = 20000
EPS = .0001


def sources(part):
    count = 48 if part=='train' else 24
    first = 163001 if part=='train' else 163101
    return [(s,i,s+1000) for s in range(first,first+4) for i in range(count)]


def prices(n):
    u,v = n*(n+6),(n+3)*(n+9)
    a,t = 240*u+24000,1360*(u+v)+240*u
    return np.array([0,a,t,a+t,2*t],np.int64)


def cost(d):
    return (.8*d['current']+.2*d['old']+5.e-10*d['mac']).mean(-1)


def fit(x,y,idx):
    x = x.reshape(-1,x.shape[-1])
    y = y.reshape(len(x),-1)
    center,scale = x.mean(0),x.std(0).clip(min=1.e-9)
    hidden = np.random.default_rng(165000+idx).normal(0,1/np.sqrt(x.shape[1]),(x.shape[1],48))
    a = (x-center)/scale
    design = np.concatenate([a,np.tanh(a @ hidden)],axis=1)
    z = design-design.mean(0)
    w = np.linalg.solve(z.T @ z+8*np.eye(z.shape[1]),z.T @ (y-y.mean(0)))
    return dict(center=center,scale=scale,hidden=hidden,w=w,b=y.mean(0)-design.mean(0) @ w)


def predict(model,x):
    a = (x-model['center'])/model['scale']
    z = np.concatenate([a,np.tanh(a @ model['hidden'])],axis=-1)
    return z @ model['w']+model['b']


def inputs(x,stage,obs=None,first=None,second=None):
    if stage==0:
        return x
    fields = {1:(obs,),2:(first,),3:(obs,first),4:(first,second)}
    return np.concatenate([x,*fields[stage]],axis=-1)


def decide(values):
    return np.concatenate([np.zeros_like(values[...,:1]),values],axis=-1).argmax(-1)


def train(d):
    y = cost(d)
    x = d['x']
    f = [inputs(x,s,d['obs'],d['probe'][:,:,0],d['probe'][:,:,1]) for s in range(5)]
    # Disjoint lines for terminal effects, decisions after one query, and first query.
    models = [fit(z[:96],y[:96,:,i,0]-y[:96,:,i,1],i) for i,z in enumerate(f)]
    action = np.stack([(predict(models[i],z)[...,0]>0).astype(int) for i,z in enumerate(f)],-1)
    value = h.take(y,action)
    for i,targets in [(1,[3]),(2,[3,4])]:
        gains = value[:,:,i:i+1]-value[:,:,targets]
        models.append(fit(f[i][96:144],gains[96:144],i+4))
    after_a = np.array([1,3])[decide(predict(models[5],f[1]))]
    after_t = np.array([2,3,4])[decide(predict(models[6],f[2]))]
    targets = value[:,:,:1]-np.stack([h.take(value,after_a),h.take(value,after_t)],axis=-1)
    models.append(fit(x[144:],targets[144:],7))
    return models,int(value[144:].mean((0,1)).argmin())


def select(models,x,ask):
    # The only access to new evidence is through paid calls, in chosen order.
    gate = predict(models[7],x)
    start = int(decide(gate))
    a = first = second = None
    follow = np.zeros(2)
    stage = start
    if start==1:
        a = ask('A')
        follow[0] = predict(models[5],inputs(x,1,a))[0]
        if follow[0]>0:
            first = ask('T1')
            stage = 3
    elif start==2:
        first = ask('T1')
        follow = predict(models[6],inputs(x,2,None,first))
        extra = int(decide(follow))
        if extra==1:
            a = ask('A')
            stage = 3
        elif extra==2:
            second = ask('T2')
            stage = 4
    terminal = predict(models[stage],inputs(x,stage,a,first,second))[0]
    return np.array([start,stage,int(terminal>0),*gate,*follow,terminal])


class Experiment:
    def __init__(self,parent,rate,seed,line,law):
        self.parent,self.rate,self.seed,self.line,self.law = parent,rate,seed,line,law
        self.snapshot = h.pack(parent)
        self.replies = {}
        self.fees = prices(parent.n)
        self.charged = 0

    def stream(self,t,key):
        return life.stream(self.seed,self.line,t,key)

    def data(self,t,key,n,law=None):
        return d0.world(self.stream(t,key),n,self.law if law is None else law)

    def copy(self,action):
        if not action:
            return deepcopy(self.parent)
        return self.parent.grow(3,self.stream(4,30),cap=15)

    def ask(self,name):
        if name in self.replies or name not in ('A','T1','T2') or (name=='T2' and 'T1' not in self.replies):
            raise ValueError('Invalid request')
        if name=='A':
            sample = self.data(4,40,24)
            err,sat = h.evaluate(self.parent,sample)
            result = [err,sat,np.mean(sample[1]**2)]
            self.charged += self.fees[1]
        else:
            key = 50 if name=='T1' else 60
            sample = self.data(4,key,16)
            check = self.data(4,key+1,24)
            old = self.data(4,key+2,16,0)
            fixed,grow = self.copy(0),self.copy(1)
            before = fixed.loss(check)
            mac = d0.forecast_macs(fixed,check)
            for net in (fixed,grow):
                for _ in range(2):
                    mac += net.train(sample,self.rate)
                mac += d0.forecast_macs(net,check)+d0.forecast_macs(net,old)
            assert mac==self.fees[2]
            self.charged += mac
            f,g = fixed.loss(check),grow.loss(check)
            u,v = fixed.loss(old),grow.loss(old)
            result = [before,f,g,f-g,u,v,u-v]
        np.testing.assert_array_equal(self.snapshot,h.pack(self.parent))
        self.replies[name] = np.asarray(result)
        return self.replies[name]

    def deploy(self,stage,action):
        net = self.copy(action)
        records = []
        budget,unit = h.tariff(self.parent.n+3)*6,h.tariff(net.n)
        for t in range(4,10):
            fee = self.fees[stage] if t==4 else 0
            steps = (budget-fee)//unit
            obs = d0.split(self.data(t,10,48),0,24)
            batch = d0.concat(obs,d0.split(obs,0,16))
            mac = fee+sum(net.train(batch,self.rate) for _ in range(steps))
            assert 0<steps and 0<=budget-mac<unit
            mac += RESERVE if t==4 else 0
            assert mac<=h.CAP
            records.append([net.loss(self.data(t,20,96)),net.loss(self.data(t,21,96,0)),
                            mac,steps])
        return np.array(records),h.pack(net)


def simulate(args):
    part,idx,models = args
    source,num,seed = sources(part)[idx]
    initial = h.prev.training_start(source,num)
    parent,rate = initial['model'],initial['lr']
    reserve = d0.concat(*(d0.split(life.observed(source,num,g),36,40) for g in (1,10,11,12)))
    arrays = {k:[] for k in ('x','obs','probe','trace','log','fees','invariance','snapshots','deployed')}
    for code in SEQ:
        seq = list(map(int,code))
        history = [d0.world(life.stream(seed,num,t+1,10),48,law) for t,law in enumerate(seq[:3])]
        x,base = h.prepare(parent,rate,history,reserve)
        e = Experiment(base,rate,seed,num,seq[-1])
        actual = np.zeros((5,2,6,4))
        chosen = None
        weights = np.zeros(332)
        trace = np.zeros(8)
        if models is not None:
            trace = select(models,x,e.ask)
            chosen = tuple(map(int,trace[1:3]))
            assert e.charged==e.fees[chosen[0]]
            assert tuple(e.replies)=={(0,0):(),(1,1):('A',),(1,3):('A','T1'),
                    (2,2):('T1',),(2,3):('T1','A'),(2,4):('T1','T2')}[(int(trace[0]),chosen[0])]
            actual[chosen],weights = e.deploy(*chosen)
        # Evaluation only. Neither unrevealed requests nor exams reach select().
        for q in ('A','T1','T2'):
            if q not in e.replies:
                e.ask(q)
        discrepancy = np.abs(e.copy(1).forward(reserve[0])[0]-base.forward(reserve[0])[0]).max()
        assert discrepancy<=1.e-12
        for stage in range(5):
            for act in (0,1):
                if chosen!=(stage,act):
                    actual[stage,act],_ = e.deploy(stage,act)
        np.testing.assert_array_equal(h.pack(base),e.snapshot)
        for k,v in zip(arrays,(x,e.replies['A'],[e.replies['T1'],e.replies['T2']],
                                trace,actual,e.fees,discrepancy,e.snapshot,weights),strict=True):
            arrays[k].append(v)
    return {k:np.stack(z) for k,z in arrays.items()}


def generate(part,out,workers,models=None):
    ids = sources(part)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        items = list(pool.map(simulate,[(part,i,models) for i in range(len(ids))]))
    d = {k:np.stack([a[k] for a in items]) for k in items[0]}
    assert all(np.isfinite(v).all() for v in d.values())
    d['seeds'] = np.array(ids)
    journal = d.pop('log')
    for j,k in enumerate(('current','old','mac','steps')):
        d[k] = journal[...,j].astype(np.int64 if j>=2 else float)
    snapshots,final = d.pop('snapshots'),d.pop('deployed')
    if part=='test':
        for i in range(0,len(ids),12):
            np.savez_compressed(out/f'weights_{i:02}.npz',snapshots=snapshots[i:i+12],
                                deployed=final[i:i+12])
    else:
        d.pop('trace')
    np.savez_compressed(out/(part+'.npz'),**d)
    print(part,len(ids),'lines',len(ids)*8,'situations',d['invariance'].max(),flush=True)
    return d

def contrast(diff):
    v = diff.mean(-1)
    assert v.shape==(96,) and np.all(np.isfinite(v))
    m,se = v.mean(),v.std(ddof=1)/np.sqrt(96)
    w = student.ppf(.975,95)*se
    p = float(2*student.sf(abs(m)/se,95)) if se else float(m==0)
    return dict(mean=m,low=m-w,high=m+w,p=p,series=v.reshape(4,24).mean(1).tolist(),
                positive=int((v>0).sum()))


def family(table,net):
    rows = {k:contrast(v-net) for k,v in table.items()}
    last = 0.
    for i,r in enumerate(sorted(rows.values(),key=lambda z:z['p'])):
        last = max(last,min(1.,(len(rows)-i)*r['p']))
        r.update(holm=last,passed=bool(last<=.05 and r['low']>0 and
                 sum(v>0 for v in r['series'])>=3))
    return rows


def labels(loss):
    g = loss[...,0,:]-loss[...,1,:]
    both,late = g.mean(-1),g[...,3:].mean(-1)
    return np.where((both>EPS)&(late>EPS),1,np.where((both< -EPS)&(late< -EPS),-1,0))


def risk(label,action):
    result = {}
    for value,key in ((1,'benefit'),(-1,'harm'),(0,'uncertain')):
        mask = label==value
        result[key] = dict(n=int(mask.sum()),lines=int(mask.any(-1).sum()),
                           grow=int((mask&(action==1)).sum()))
    return result


def allowed(r):
    a,b = r['benefit'],r['harm']
    return bool(min(a['n'],b['n'])>=24 and min(a['lines'],b['lines'])>=12 and
                5*a['grow']>=3*a['n'] and 4*b['grow']<=b['n'])


def analyze(d,models,best):
    x,obs,probe,trace = (d[k] for k in ('x','obs','probe','trace'))
    start,stage,action = trace[...,:3].astype(int).transpose(2,0,1)
    for i,j in [(1,6),(2,7),(4,5)]:
        np.testing.assert_array_equal(x[:,i],x[:,j])
        np.testing.assert_array_equal(start[:,i],start[:,j])
    scores = np.stack([predict(models[k],inputs(x,k,obs,probe[:,:,0],probe[:,:,1]))[...,0]
                       for k in range(5)],-1)
    acts = (scores>0).astype(int)
    np.testing.assert_array_equal(action,h.take(acts,stage))
    loss = .8*d['current']+.2*d['old']+5.e-10*d['mac']
    y = loss.mean(-1)
    v = h.take(y,acts)
    no_t = (trace[...,3]>0).astype(int)
    net = h.take(v,stage)
    perm = h.take(v.mean(1,keepdims=True).repeat(8,axis=1),stage).mean(-1)
    rule = (.8*probe[:,:,0,3]+.2*probe[:,:,0,6]>0).astype(int)
    main = family(dict(immediate=v[:,:,0],mandatory=v[:,:,2],no_trial=h.take(v,no_t),
                       shuffled=np.repeat(perm[:,None],8,axis=1)),net)
    controls = family(dict(best=v[:,:,best],repeat=v[:,:,4],reserve=v[:,:,3],
                           fixed=y[:,:,0,0],grow=y[:,:,0,1],rule=h.take(y[:,:,2],rule)),net)
    status = labels(loss)
    pre,post = status[:,:,0],h.take(status,stage)
    before,after = risk(pre,action),risk(post,action)
    tested = stage>=2
    raw = acts[:,:,0]
    def count(q):
        return int(q.sum())
    counts = dict(immediate=count(stage==0),observed=count(stage==1),tested=count(tested),
                  adopted=count(tested&(action==1)),rollback=count(tested&(action==0)),
                  grew=count(action==1),changed=count(action!=raw),
                  changed_by_trial=count(tested&(action!=raw)),reversed_sign=count(pre*post==-1),
                  up=count(tested&(action>raw)),down=count(tested&(action<raw)))
    paths = {}
    for i,j,k in [(0,0,'direct'),(1,1,'A'),(2,2,'T'),(1,3,'AT'),(2,3,'TA'),(2,4,'TT')]:
        mask = (start==i)&(stage==j)
        paths[k] = dict(n=count(mask),grow=count(mask&(action==1)),
                        benefit=count(mask&(pre==1)),harm=count(mask&(pre==-1)),
                        delta_sum=float((v[:,:,0]-net)[mask].sum()))
    billed = h.take(d['fees'],stage)
    spent = h.take(h.take(d['mac'].sum(-1),acts),stage)
    old = d['old'][...,3:].mean(-1)
    old_net = h.take(h.take(old,acts),stage).mean()
    old_fixed = old[:,:,0,0].mean()
    guard = bool(old_net<=1.05*old_fixed)
    covered = bool(min(counts['immediate'],counts['tested'])>=24 and
                   min(counts['adopted'],counts['rollback'])>=12)
    primary = bool(covered and allowed(before) and all(z['passed'] for z in main.values()))
    twin = {}
    for i,j in [(1,6),(2,7),(4,5)]:
        optimal = y[:,:,0].argmin(-1)
        twins = optimal[:,i]!=optimal[:,j]
        twin[SEQ[i][:3]] = dict(different_best=count(twins),
                different_decision=count(action[:,i]!=action[:,j]),
                correct_both=count(twins&(action[:,i]==optimal[:,i])&(action[:,j]==optimal[:,j])),
                different_stage=count(stage[:,i]!=stage[:,j]))
    same = h.take(y[:,:,0],action)
    direct = v[:,:,0]
    return dict(primary=primary,practical=bool(primary and guard and all(z['passed'] for z in controls.values())),
                coverage=covered,risk_ok=allowed(before),main=main,controls=controls,best=STATES[best],
                old_net=old_net,old_fixed=old_fixed,retention=guard,counts=counts,paths=paths,
                before=before,after=after,twins=twin,mean_loss=net.mean(),
                plan_loss=dict(zip(STATES,v.mean((0,1)).tolist())),
                mean_paid_mac=spent.mean(),mean_experiment_mac=billed.mean(),
                decision_gain=(direct-same).mean(),resource_effect=(same-net).mean(),
                oracle_immediate=y[:,:,0].min(-1).mean(),
                oracle_all=y.min((2,3)).mean())


def main(out,workers):
    out.mkdir(exist_ok=False)
    train_data = generate('train',out,workers)
    models,best = train(train_data)
    np.savez_compressed(out/'models.npz',best=best,**{f'{i}_{key}':arr
                        for i,m in enumerate(models) for key,arr in m.items()})
    test_data = generate('test',out,workers,models)
    report = analyze(test_data,models,best)
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('primary',report['primary'],'practical',report['practical'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    if not __debug__ or not 1<=args.workers<=8:
        parser.error('Enable assertions and select 1 to 8 processes')
    main(args.out,args.workers)
