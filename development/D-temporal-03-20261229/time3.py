"""IPVP D-temporal-03. No policy receives the true phase or shift time."""
from pathlib import Path
import argparse
import csv
import json
import platform

import numpy as np
import torch
from torch import nn

SEEDS = (730291,730303,730319)
PERIODS = (3,4,5,7)
POLICY = ('agent','restricted','random_outside','long','recent','next','cycle','random')
WORLDS = ('stable','shift','miss_stable','miss_shift')
T = 16


def rng(seed,p,stream):
    return np.random.default_rng(np.random.SeedSequence([seed,p,stream]))


def draw(seed,p,n,training):
    r=rng(seed,p,1 if training else 5)
    old=r.integers(p,size=n)
    new=(old+r.integers(1,p,size=n))%p
    onset=r.integers(6,11,size=n)
    phase=np.where(np.arange(T)>=onset[:,None],new[:,None],old[:,None])
    if training:
        target=np.where(r.integers(2,size=(n,1)),phase,old[:,None])[None]
    else:
        status=np.broadcast_to(old[:,None],phase.shape)
        target=np.stack([status,phase,status,phase])
    u=r.random((n,T,p))
    bits=u<np.where(target[:,:,:,None]==np.arange(p),.80,.03)
    if not training:
        bits[2:,np.arange(n),onset,:]=False
    return old,new,onset,target,bits


def proposal(p,a,b):
    # Uniform phase prior; relative likelihood vs an inactive observation.
    n,t=a.shape
    if t:
        ids=(a[:,:,None]==np.arange(p))
        last=(ids*np.arange(1,t+1)[None,:,None]).max(1)
        pos=(ids & b[:,:,None]).sum(1)
        neg=ids.sum(1)-pos
        z=pos*np.log(.8/.03)+neg*np.log(.2/.97)
    else:
        last=np.zeros((n,p))
        z=last
        pos=neg=last
    best=z.max(1,keepdims=True)
    choice=np.where(z==best,last,t+1).argmin(1)
    prob=np.exp(z-best)
    return choice,prob/prob.sum(1,keepdims=True),pos,neg,(t+1-last)


def features(p,a,b):
    """Same feature map for each position. a and b are strict prefixes."""
    n,t=a.shape
    pos=np.arange(p)[None,:]
    l,u,plus,minus,age=proposal(p,a,b)
    r,v,*_=proposal(p,a[:,-3:],b[:,-3:])
    f=[u,v,plus/8,minus/5,age/8,pos==l[:,None],pos==r[:,None],
       u.max(1,keepdims=True),v.max(1,keepdims=True),(l==r)[:,None],
       np.full((n,1),1/p)]
    for j in range(1,7):
        if j<=t:
            at=pos==a[:,[-j]]
            seen=b[:,[-j]]
            f.extend([at,seen,at&seen])
        else:
            f.extend([np.zeros((n,p))]*3)
    return np.stack(np.broadcast_arrays(*f),axis=-1).astype('float32'),l,r


def rollout(seed,p,n):
    bits=draw(seed,p,n,True)[-1][0]
    r=rng(seed,p,2)
    which=r.integers(9,size=(n,T))
    other=r.integers(p,size=(n,T))
    row=np.arange(n)
    a=np.zeros((n,T),int)
    b=np.zeros((n,T),bool)
    inputs=[]
    for t in range(T):
        x,l,s=features(p,a[:,:t],b[:,:t])
        step=(a[:,t-1]+~b[:,t-1])%p if t else np.zeros(n,int)
        a[:,t]=np.select([which[:,t]<3,which[:,t]<5,which[:,t]<7],
                         [other[:,t],l,s],default=step)
        b[:,t]=bits[row,t,a[:,t]]
        inputs.append(x[row,a[:,t]])
    return np.stack(inputs,1).reshape(n*T,-1), b.ravel(),(a+8*b).astype('uint8')


def network():
    return nn.Sequential(nn.Linear(29,48),nn.Tanh(),nn.Linear(48,24),nn.Tanh(),nn.Linear(24,1))


def fit(seed,n,steps):
    torch.manual_seed(seed)
    m=network()
    optimizer=torch.optim.Adam(m.parameters(),lr=.003)
    samples=[rollout(seed,p,n) for p in PERIODS[:3]]
    x,y=[torch.from_numpy(np.concatenate(z)).float() for z in list(zip(*samples))[:2]]
    batches=rng(seed,0,3).integers(len(y),size=(steps,512))
    loss=np.zeros(steps,np.float32)
    for i,ix in enumerate(batches):
        scores=m(x[ix]).flatten()
        value=nn.functional.binary_cross_entropy_with_logits(scores,y[ix])
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        loss[i]=value.detach().item()
    arrays={'observed':np.stack([z[-1] for z in samples]),'loss':loss}
    arrays.update({'model_'+k:v.numpy() for k,v in m.state_dict().items()})
    return arrays


def restore(arrays):
    model=network()
    model.load_state_dict({k[6:]:torch.from_numpy(v) for k,v in arrays.items() if k.startswith('model_')})
    return model.eval()


@torch.no_grad()
def decide(p,a,b,m,control='agent',random=None):
    x,l,r=features(p,a,b)
    scores=m(torch.from_numpy(x)).numpy()[...,0]
    within=(np.arange(p)==l[:,None])|(np.arange(p)==r[:,None])
    first=scores.argmax(1)
    restricted=np.where(within,scores,-np.inf).argmax(1)
    if control=='restricted':
        first=restricted
    if control=='random_outside':
        alternative=np.where(~within,random,-1).argmax(1)
        first=np.where((first!=l)&(first!=r),alternative,first)
    return first,restricted,l,r


def play(seed,p,bits,m):
    worlds,n,_,_=bits.shape
    u=worlds*n
    bits=bits.reshape(u,T,p)
    ids=np.arange(u)
    random=np.tile(rng(seed,p,8).random((n,T,p)),(worlds,1,1))
    records=[]
    memory=np.empty((u,T),np.uint16)
    for policy in POLICY:
        a=np.zeros((u,T),int)
        b=np.zeros((u,T),bool)
        for t in range(T):
            prefix=(a[:,:t],b[:,:t])
            if policy=='random':
                index=random[:,t].argmax(1)
            elif policy=='cycle':
                index=t%p
            elif policy=='next':
                index=(a[:,t-1]+~b[:,t-1])%p if t else 0
            elif policy in ('long','recent'):
                args=prefix if policy=='long' else tuple(q[:,-3:] for q in prefix)
                index=proposal(p,*args)[0]
            else:
                index,best,l,r=decide(p,*prefix,m,policy,random[:,t])
                if policy=='agent':
                    memory[:,t]=l+8*r+64*best
            a[:,t]=index
            b[:,t]=bits[ids,t,index]
        records.append((a+8*b).reshape(worlds,n,T))
    return np.stack(records).astype('uint8'),memory.reshape(worlds,n,T)


def intervene(p,signals,m,s,trace,mem):
    # First outside decision in S..S+3. Full shadow trajectories through the next two probes.
    a=trace%8
    b=(trace//8).astype(bool)
    mask=(a!=mem%8)&(a!=mem//8%8)
    window=s[:,None]+np.arange(4)
    where=np.take_along_axis(mask,window,axis=1)
    at=np.where(where.any(1),s+where.argmax(1),-1)
    included=np.flatnonzero(at>=0)
    donor=np.full(len(s),-1,int)
    donor[included]=np.roll(included,1)
    out=np.full((2,len(s),3),255,np.uint8)
    for t in range(6,14):
        rows=np.flatnonzero(at==t)
        if not len(rows):
            continue
        for arm in (0,1):
            ap=a[rows].copy()
            bp=b[rows].copy()
            if arm==0:
                bp[:,t]=b[donor[rows],at[donor[rows]]]
            else:
                ap[:,t]=mem[rows,t]//64
                bp[:,t]=signals[rows,t,ap[:,t]]
            for q in (t+1,t+2):
                ap[:,q]=decide(p,ap[:,:q],bp[:,:q],m)[0]
                bp[:,q]=signals[rows,q,ap[:,q]]
            out[arm,rows]=ap[:,t:t+3]+8*bp[:,t:t+3]
    assert np.all(out[:,included]<16)
    return dict(at=at.astype('int8'),donor=donor.astype('int16'),shadow=out)


def exam(seed,p,n,m):
    old,new,s,truth,signals=draw(seed,p,n,False)
    tr,mem=play(seed,p,signals,m)
    t=np.arange(T)
    for w in range(1,4):
        assert np.all((tr[:,0]==tr[:,w])[:,t<s[:,None]])
        assert np.all((tr[:,0]%8==tr[:,w]%8)[:,t<=s[:,None]])
    assert np.all((tr[:,2]==tr[:,3])[:,t<=s[:,None]])
    assert np.all((tr[:,2]%8==tr[:,3]%8)[:,t<=s[:,None]+1])
    changes=intervene(p,signals[1],m,s,tr[0,1],mem[1])
    return dict(old=old.astype('uint8'),new=new.astype('uint8'),onset=s.astype('uint8'),
                truth=truth.astype('uint8'),bits=np.packbits(signals,axis=-1)[...,0],
                trace=tr,memory=mem,**changes)


def extract(raw):
    s=raw['onset']
    n=len(s)
    r=np.arange(n)[:,None]
    idx=s[:,None]+np.arange(6)
    acts=raw['trace'][:,:,r,idx]%8
    phase=raw['truth'][:,r,idx]
    mem=raw['memory'][:,r,idx]
    l=mem%8
    short=mem//8%8
    outside=(acts[0]!=l)&(acts[0]!=short)
    both=(phase!=l)&(phase!=short)
    e=np.flatnonzero(raw['at']>=0)
    t=raw['at'][e]
    target=raw['new'][e,None]
    actual=raw['trace'][0,1,e[:,None],t[:,None]+np.arange(3)]%8
    shadows=raw['shadow'][:,e]%8
    ok=np.concatenate((actual[None],shadows))==target
    event=raw['memory'][1,e,t]
    lost=(event%8!=target[:,0])&(event//8%8!=target[:,0])
    return acts==phase,outside,both,l!=short,ok[:,:,1:].mean(-1),lost


def rate(v,m):
    return float(v[m].mean()) if m.any() else 0.


def analyze(seed,label,arrays):
    stats=list(zip(*(extract(z) for z in arrays)))
    hits,exit_,both,disagree=[np.concatenate(q,axis=-2) for q in stats[:4]]
    shadow,lost=[np.concatenate(q,axis=-1) for q in stats[4:]]
    n=hits.shape[-2]
    rows=[]
    for i,k in enumerate(POLICY):
        for j,name in enumerate(WORLDS):
            v=hits[i,j]
            rows.append(dict(seed=seed,p=label,policy=k,world=name,hit=v.mean(),
                             delay=np.where(v.any(1),v.argmax(1),6).mean(),miss=(~v.any(1)).mean(),
                             late=v[:,3:].mean()))
    x,y=exit_[:2],both[:2]
    e,f=rate(x,y),rate(x,~y)
    d=disagree[:2]
    selective=y.sum()>=100 and (~y).sum()>=100 and e-f>=.2 and f<=.15
    a,b,c=shadow
    gain_bit=float(np.mean(a-b)) if len(a) else 0.
    gain_block=float(np.mean(a-c)) if len(a) else 0.
    info=len(a)>=200 and min(gain_bit,gain_block)>=.03
    cost=hits[1,0].mean()-hits[0,0].mean()
    result=dict(seed=seed,p=label,both_wrong=int(y.sum()),other=int((~y).sum()),
                out_both=int(x[y].sum()),out_other=int(x[~y].sum()),
                rate_both=e,rate_other=f,selective=bool(selective),
                diff_wrong=int((d&y).sum()),diff_right=int((d&~y).sum()),
                diff_rate_both=rate(x,d&y),diff_rate_other=rate(x,d&~y),
                outside_shift=x[1].mean(),outside_stable=x[0].mean(),
                lost_stable=(x[0]&~y[0]).mean(),stable_cost=cost,
                selected=len(a),subset=int(lost.sum()),
                real=rate(a,np.ones_like(lost)),permuted=rate(b,np.ones_like(lost)),
                forced=rate(c,np.ones_like(lost)),bit_gain=gain_bit,block_gain=gain_block,
                subset_bit=rate(a-b,lost),subset_block=rate(a-c,lost),information=bool(info))
    if len(arrays)>1:
        m=n//len(arrays)
        random=rng(seed,0,9)
        draws=random.integers(m,size=(5000,len(arrays),m))+m*np.arange(len(arrays))[None,:,None]
        ok=cost<=.05
        for rule,threshold in (('restricted',.05),('next',.01),('random_outside',.01)):
            v=hits[0,1].mean(1)-hits[POLICY.index(rule),1].mean(1)
            lo,hi=np.quantile(v[draws].mean((1,2)),[.025,.975])
            result.update({rule+'_gain':v.mean(),rule+'_low':lo,rule+'_high':hi})
            ok=ok and v.mean()>=threshold and lo>0
        result.update(practical=bool(ok),primary=bool(ok and selective and info))
    return rows,result


def table(path,rows,check):
    if check:
        with path.open() as f:
            if list(csv.DictReader(f))!=[{k:str(v) for k,v in row.items()} for row in rows]:
                raise ValueError(path)
    else:
        with path.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def run(out,check,smoke):
    if not __debug__:
        raise RuntimeError('Assertions required')
    if not check:
        out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds,train,n,steps=((77991,),80,32,8) if smoke else (SEEDS,4096,512,1500)
    metrics,decisions,details=[],[],[]
    def save(name,data):
        path=out/(name+'.npz')
        if not check:
            np.savez_compressed(path,**data)
        else:
            with np.load(path,allow_pickle=False) as f:
                assert set(data)==set(f.files)
                for k,v in data.items():
                    np.testing.assert_array_equal(v,f[k],strict=True)
    for seed in seeds:
        arrays=fit(seed,train,steps)
        save(f'fit_{seed}',arrays)
        model=restore(arrays)
        episodes=[]
        for p in PERIODS:
            raw=exam(seed,p,n,model)
            save(f'events_{seed}_{p}',raw)
            episodes.append(raw)
            rows,effects=analyze(seed,p,[raw])
            metrics+=rows
            details.append(effects)
        rows,effects=analyze(seed,'3-5',episodes[:3])
        metrics+=rows
        decisions.append(effects)
        print('completed',seed,flush=True)
    table(out/'metrics.csv',metrics,check)
    table(out/'decisions.csv',decisions,check)
    table(out/'by_period.csv',details,check)
    meta=dict(seeds=seeds,periods=PERIODS,policies=POLICY,worlds=WORLDS,
              python=platform.python_version(),machine=platform.machine(),
              numpy=np.__version__,torch=str(torch.__version__),threads=torch.get_num_threads(),
              primary=all(d['primary'] for d in decisions))
    text=json.dumps(meta,indent=2,allow_nan=False)+'\n'
    if check:
        assert (out/'run.json').read_text()==text
        print('Exact replay passed.')
    else:
        (out/'run.json').write_text(text)
    print(text)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--check',action='store_true')
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run(args.out,args.check,args.smoke)
