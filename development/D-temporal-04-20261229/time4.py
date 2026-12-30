"""IPVP D-temporal-04. Is a paid, independent reading worth requesting?"""
import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np
import torch
from torch import nn


SEEDS=tuple(range(840301,840314))
PRICE=.15
CRITICAL=2.178813
P=4
T=12
ARMS=('agent','keep','buy','conflict','ablated','rule','random','permuted','duplicate')


def rng(seed,stage):
    return np.random.default_rng(np.random.SeedSequence([seed,stage]))


def draw(seed,stage,n,pair):
    """Same exogenous random numbers for both continuations of a family."""
    r=rng(seed,stage)
    old=r.integers(P,size=n)
    new=(old+r.integers(1,P,size=n))%P
    onset=r.integers(6,11,size=n)
    worlds=(np.tile([False,True],n).reshape(n,2) if pair else r.random((n,1))<.5)
    w=worlds.shape[1]
    truth=np.where(worlds,new[:,None],old[:,None])
    phase=np.where(np.arange(T)>=onset[:,None,None],truth[:,:,None],old[:,None,None])
    explore=r.random((n,T))<.20
    explore[:,0]=True
    random=r.integers(P,size=(n,T))
    u=r.random((n,T,P))
    a=np.empty((n,w,T),np.int8)
    b=np.empty_like(a)
    for t in range(T):
        a[:,:,t]=random[:,t,None] if t==0 else np.where(
            explore[:,t,None],random[:,t,None],(a[:,:,t-1]+1-b[:,:,t-1])%P)
        noise=u[np.arange(n)[:,None],t,a[:,:,t]]
        b[:,:,t]=noise<np.where(a[:,:,t]==phase[:,:,t],.8,.03)
    # A separate random stream. Independent of prior evidence given current phase.
    s=rng(seed,stage+50)
    offset=np.where(s.random(n)<.85,0,s.integers(1,P,size=n))
    sensor=(truth+offset[:,None])%P
    return dict(history=(a+4*b).reshape(-1,T),phase=truth.ravel().astype('int8'),
                sensor=sensor.ravel().astype('int8'),old=old.astype('int8'),new=new.astype('int8'),
                onset=onset.astype('int8'),shift=worlds.ravel())


def recommendation(a,b):
    # Same MLE and tie break as D-temporal-03.
    last=[]
    z=[]
    for j in range(P):
        where=a==j
        pos=(where & (b==1)).sum(1)
        neg=where.sum(1)-pos
        z.append(pos*np.log(.8/.03)+neg*np.log(.2/.97))
        last.append((where*np.arange(1,a.shape[1]+1)).max(1))
    score=np.column_stack(z)
    priority=np.column_stack(last)
    return np.where(score==score.max(1,keepdims=True),priority,T+1).argmin(1).astype('int8')


def features(history):
    """Only recorded probes. The last coordinate is R's single message to the gate."""
    a,b=history%4,history//4
    l=recommendation(a,b)
    r=recommendation(a[:,-3:],b[:,-3:])
    L=a==l[:,None]
    yes=L & (b==1)
    no=L & (b==0)
    x=[]
    for span in (1,3,6,12):
        sl=slice(-span,None)
        x.extend((yes[:,sl].mean(1),no[:,sl].mean(1),L[:,sl].mean(1),b[:,sl].mean(1)))
    x.append(1-(yes*np.arange(1,T+1)).max(1)/T)
    for j in (1,2,3,4):
        x.extend((b[:,-j],L[:,-j]))
    x.append(l==r)
    return np.column_stack(x).astype('float32'),l,r


def network():
    return nn.Sequential(nn.Linear(26,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2))


def observe(seed,n):
    # Randomized acquisition. Only observed outcome and the binary reward reach training.
    d=draw(seed,1,n,False)
    x,l,_=features(d['history'])
    action=rng(seed,2).integers(2,size=n,dtype=np.int64)
    chosen=np.where(action==0,l,d['sensor'])
    success=chosen==d['phase']
    observed=np.where(action==0,-1,d['sensor']).astype('int8')
    return x,action,success,dict(history=d['history'],action=action.astype('int8'),
                                 success=success,observed=observed)


def fit(seed,n,steps):
    x,a,y,raw=observe(seed,n)
    batches=rng(seed,3).integers(n,size=(steps,512))
    targets=torch.Tensor(y)
    idx=torch.from_numpy(a)
    save={}
    for name in ('agent','ablated'):
        torch.manual_seed(seed)
        model=network()
        if name=='ablated':
            x[:,-1]=0
        data=torch.from_numpy(x)
        opt=torch.optim.Adam(model.parameters(),lr=.003)
        history=np.zeros(steps,np.float32)
        for t,ix in enumerate(batches):
            pred=model(data[ix]).gather(1,idx[ix,None])[:,0]
            loss=nn.functional.binary_cross_entropy_with_logits(pred,targets[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
            history[t]=loss.detach().item()
        save[name+'_loss']=history
        save.update({name+'_'+k:v.numpy() for k,v in model.state_dict().items()})
    return raw,save


def restore(state,name):
    model=network()
    model.load_state_dict({k:torch.from_numpy(state[name+'_'+k]) for k in model.state_dict()})
    return model.eval()


@torch.no_grad()
def score(model,x,message):
    z=x.copy()
    z[:,-1]=message
    return torch.sigmoid(model(torch.from_numpy(z))).numpy()


def rules(history,l):
    a,b=history%4,history//4
    yes=(a==l[:,None])&(b==1)
    options=[]
    names=[]
    for span in range(1,7):
        misses=span-yes[:,-span:].sum(1)
        for cutoff in range(span+2):
            options.append(misses>=cutoff)
            names.append((span,cutoff))
    return np.column_stack(options),np.array(names,np.int8)


def payoff(d,l):
    return np.column_stack([l==d['phase'],(d['sensor']==d['phase']).astype(float)-PRICE])


def calibrate(seed,n):
    d=draw(seed,4,n,False)
    _,l,r=features(d['history'])
    candidates,names=rules(d['history'],l)
    values=payoff(d,l)
    raw=np.where(candidates,values[:,1:2],values[:,:1])
    totals=np.stack([raw[(l==r)==j].mean(0) for j in (0,1)])
    return dict(rule_index=totals.argmax(1),rule_names=names,calibration=totals)


def evaluate(seed,n,state):
    d=draw(seed,5,n,True)
    h=d['history']
    x,l,r=features(h)
    agree=l==r
    net=restore(state,'agent')
    scores=np.stack([score(net,x,j) for j in (0,1)]+[score(restore(state,'ablated'),x,0)],axis=1)
    delta=scores[:,:,1]-scores[:,:,0]
    row=np.arange(len(l))
    select=delta[row,agree.astype(int)]>PRICE
    checks=delta[:,:2]>PRICE
    rule=rules(h,l)[0][row,state['rule_index'][agree.astype(int)]]
    # The sensor result has not entered any of the strategies.
    actions=np.column_stack([select,np.zeros_like(agree),np.ones_like(agree),~agree,
                             delta[:,2]>PRICE,rule])
    return dict(**d,long=l,recent=r,scores=scores,actions=actions,checks=checks)


def summarize(seed,d):
    l,r,truth,sensor=[d[k] for k in ('long','recent','phase','sensor')]
    agree=l==r
    right=l==truth
    chosen=d['actions']
    q=chosen[:,0]
    u=payoff(d,l)
    values=np.where(chosen,u[:,1:2],u[:,:1])
    # Exact expected payoff of budget-matched random selection in each agreement stratum.
    budget=np.where(agree,q[agree].mean(),q[~agree].mean())
    random=u[:,0]+(u[:,1]-u[:,0])*budget
    perm=sensor.copy()
    for flag in (0,1):
        ids=np.flatnonzero(q&(agree==flag))
        perm[ids]=np.roll(perm[ids],1)
    permuted=(np.where(q,perm,l)==truth)-q*PRICE
    duplicate=right-q*PRICE
    values=np.column_stack([values,random,permuted,duplicate])
    strata=dict(all=np.ones_like(agree),agree=agree,conflict=~agree,
                false_agree=agree&~right,true_agree=agree&right,
                shift=d['shift'],stable=~d['shift'],agree_shift=agree&d['shift'],
                agree_stable=agree&~d['shift'],L_correct=right,L_wrong=~right)
    rows=[]
    for name,ix in strata.items():
        msg=d['checks'][ix]
        row=dict(seed=seed,stratum=name,n=int(ix.sum()),bought=int(q[ix].sum()),
                 probe=q[ix].mean(),accuracy_L=right[ix].mean(),accuracy_sensor=u[ix,1].mean()+PRICE,
                 accuracy_agent=values[ix,0].mean()+q[ix].mean()*PRICE,
                 force_conflict=msg[:,0].mean(),force_agree=msg[:,1].mean(),
                 msg_effect=msg[:,0].mean()-msg[:,1].mean(),
                 switches=(msg[:,0]!=msg[:,1]).mean())
        for i,k in enumerate(ARMS):
            row['net_'+k]=values[ix,i].mean()
        for i,k in enumerate(ARMS[:6]):
            row['rate_'+k]=chosen[ix,i].mean()
        rows.append(row)
    index={r['stratum']:r for r in rows}
    fa,ta=index['false_agree'],index['true_agree']
    c=index['agree']
    metrics=dict(seed=seed,false_n=fa['n'],true_n=ta['n'],false_request=fa['probe'],
                 true_request=ta['probe'],gap=fa['probe']-ta['probe'])
    for k in ('keep','buy','random','permuted','duplicate'):
        metrics['gain_'+k]=c['net_agent']-c['net_'+k]
    for k in ('ablated','rule'):
        metrics['gain_'+k]=index['all']['net_agent']-index['all']['net_'+k]
    for k in ('L_correct','L_wrong'):
        metrics['effect_'+k]=index[k]['msg_effect']
    required=min(fa['n'],ta['n'])>=300 and fa['probe']>=.5 and ta['probe']<=.2 and metrics['gap']>=.3
    gain=min(metrics['gain_'+k] for k in ('keep','buy','random'))>=.02
    metrics['passed']=int(required and gain and metrics['gain_permuted']>=.03)
    delta=d['scores'][:,:,1]-d['scores'][:,:,0]
    rates=[]
    for price in (0.,.15,.3):
        paid=delta[np.arange(len(q)),agree.astype(int)]>price
        if price==PRICE:
            assert np.array_equal(paid,q)
        net=(np.where(paid,sensor,l)==truth)-price*paid
        rates.append(dict(seed=seed,price=price,probe=paid.mean(),probe_agree=paid[agree].mean(),
                          net=net.mean(),net_agree=net[agree].mean()))
    return rows,metrics,rates


def interval(v):
    a=np.array(v,float)
    m=a.mean()
    h=CRITICAL*a.std(ddof=1)/np.sqrt(len(a))
    return [float(m),float(m-h),float(m+h)]


def combine(lines):
    assert [r['seed'] for r in lines]==list(SEEDS)
    estimates={k:interval([r[k] for r in lines]) for k in lines[0] if k not in ('seed','passed')}
    n=sum(r['passed'] for r in lines)
    good=n>=10 and all(estimates['gain_'+k][1]>0 for k in ('keep','buy','random','permuted'))
    strong=good and all(estimates['gain_'+k][1]>0 for k in ('ablated','rule'))
    return dict(passing=n,primary=good,message_advantage=strong,estimates=estimates)


def table(file,rows,check):
    if check:
        with file.open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows]
    else:
        with file.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def run(folder,check,smoke):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        folder.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows,lines,costs=[],[],[]
    def save(name,data):
        path=folder/(name+'.npz')
        if check:
            with np.load(path,allow_pickle=False) as archive:
                assert set(data)==set(archive.files)
                for k,v in data.items():
                    np.testing.assert_array_equal(v,archive[k],strict=True)
        else:
            np.savez_compressed(path,**data)
    for seed in ((881299,) if smoke else SEEDS):
        raw,w=fit(seed,2048 if smoke else 65536,10 if smoke else 1000)
        w.update(calibrate(seed,512 if smoke else 8192))
        d=evaluate(seed,512 if smoke else 8192,w)
        save('train_'+str(seed),raw)
        save('weights_'+str(seed),w)
        save('events_'+str(seed),d)
        r,line,c=summarize(seed,d)
        rows+=r
        lines.append(line)
        costs+=c
        print(seed,'verified' if check else 'complete',flush=True)
    table(folder/'metrics.csv',rows,check)
    table(folder/'lines.csv',lines,check)
    table(folder/'costs.csv',costs,check)
    versions=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                  threads=torch.get_num_threads(),machine=platform.machine(),seeds=list(SEEDS))
    report=combine(lines) if not smoke else dict(smoke=True)
    for name,v in [('summary',report),('versions',versions)]:
        path=folder/(name+'.json')
        text=json.dumps(v,indent=2,allow_nan=False)+'\n'
        if check:
            assert path.read_text()==text
        else:
            with path.open('x') as out:
                out.write(text)
    print({k:v for k,v in report.items() if k!='estimates'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run(args.out,args.check,args.smoke)
