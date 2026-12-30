"""IPVP D-temporal-02. Forecast the return of two memory depths before probing."""
from pathlib import Path
import argparse
import csv
import json
import platform

import torch
from torch import nn
import numpy as np

SEEDS = (620291,620303,620311)
PERIODS = (3,4,5,7)
POLICY = ('agent','long','recent','two','coin','next','random')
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
    best=z.max(1,keepdims=True)
    choice=np.where(z==best,last,t+1).argmin(1)
    prob=np.exp(z-best)
    return choice,prob/prob.sum(1,keepdims=True)


def candidates(p,a,b):
    """The function has no access to anything except the history before the action."""
    n,t=a.shape
    k=max(0,t-3)
    l,u=proposal(p,a,b)
    r,v=proposal(p,a[:,k:],b[:,k:])
    rows=np.arange(n)
    features=[u[rows,l],u[rows,r],v[rows,l],v[rows,r],l==r,
              (u*v).sum(1), (u**2).sum(1),(v**2).sum(1),
              np.abs(u-v).sum(1)/2,np.full(n,1/p)]
    for j in (1,2,3,4):
        if j>t:
            features.extend([np.zeros(n)]*4)
        else:
            c=a[:,-j]
            y=b[:,-j]
            features.extend([c==l,c==r,y,(2*y.astype(int)-1)*u[rows,c]])
    return l,r,np.column_stack(features).astype(np.float32)


def training_rollout(seed,p,n):
    _,_,_,_,signals=draw(seed,p,n,True)
    bits=signals[0]
    random=rng(seed,p,2)
    which=random.integers(2,size=(n,T))
    explore=random.random((n,T))<.2
    other=random.integers(p,size=(n,T))
    a=np.zeros((n,T),int)
    b=np.zeros((n,T),bool)
    inputs=[]
    for t in range(T):
        l,r,x=candidates(p,a[:,:t],b[:,:t])
        a[:,t]=np.where(explore[:,t],other[:,t],np.where(which[:,t],r,l))
        b[:,t]=bits[np.arange(n),t,a[:,t]]
        inputs.append(x)
    keep=~explore
    trace=(a+8*b+16*which+32*explore).astype('uint8')
    return np.stack(inputs,1)[keep],which[keep],b[keep].astype('float32'),trace


def network():
    return nn.Sequential(nn.Linear(26,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2))


def fit(seed,n,steps):
    torch.manual_seed(seed)
    model=network()
    optimizer=torch.optim.Adam(model.parameters(),lr=.003)
    episodes=[training_rollout(seed,p,n) for p in PERIODS[:3]]
    x,j,y=[torch.from_numpy(np.concatenate(z)) for z in list(zip(*episodes))[:3]]
    batches=rng(seed,0,3).integers(len(y),size=(steps,512))
    loss=np.zeros(steps,np.float32)
    for i,ix in enumerate(batches):
        scores=model(x[ix]).gather(1,j[ix,None]).flatten()
        value=nn.functional.binary_cross_entropy_with_logits(scores,y[ix])
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        loss[i]=value.detach().item()
    arrays={'observed':np.stack([z[-1] for z in episodes]),'loss':loss}
    arrays.update({'model_'+k:v.numpy() for k,v in model.state_dict().items()})
    return arrays


def restore(arrays):
    model=network()
    model.load_state_dict({k[6:]:torch.from_numpy(v) for k,v in arrays.items() if k.startswith('model_')})
    return model.eval()


@torch.no_grad()
def play(seed,p,signals,model):
    """Only the currently selected bit is looked up, after each decision."""
    k,n,_,_=signals.shape
    u=k*n
    signals=signals.reshape(u,T,p)
    ids=np.arange(u)
    varying=lambda source:np.tile(source,(k,1))
    coin=varying(rng(seed,p,6).integers(2,size=(n,T)))
    random=varying(rng(seed,p,7).integers(p,size=(n,T)))
    arcs=[]
    memory=np.empty((u,T,2),np.uint8)
    for policy in POLICY:
        a=np.zeros((u,T),int)
        b=np.zeros((u,T),bool)
        for t in range(T):
            if policy=='random':
                index=random[:,t]
            elif policy=='next':
                index=np.zeros(u,int) if not t else (a[:,t-1]+~b[:,t-1])%p
            else:
                l,r,x=candidates(p,a[:,:t],b[:,:t])
                if policy=='agent':
                    logits=model(torch.from_numpy(x)).numpy()
                    use=logits[:,1]>logits[:,0]
                    memory[:,t,0],memory[:,t,1]=l,r
                elif policy=='long':
                    use=False
                elif policy=='recent':
                    use=True
                elif policy=='two':
                    use=(~b[:,t-2:t].any(1)) if t>=2 else False
                elif policy=='coin':
                    use=coin[:,t]
                else:
                    raise ValueError(policy)
                index=np.where(use,r,l)
            a[:,t]=index
            b[:,t]=signals[ids,t,index]
        arcs.append((a+8*b).reshape(k,n,T))
    return np.stack(arcs).astype('uint8'),memory.reshape(k,n,T,2)


def exam(seed,p,n,model):
    old,new,s,truth,signals=draw(seed,p,n,False)
    trace,prop=play(seed,p,signals,model)
    # Worlds must have identical actions prior to observation at onset.
    t=np.arange(T)
    for w in range(1,4):
        assert np.all((trace[:,0]==trace[:,w])[:,t<s[:,None]])
        assert np.all((trace[:,0]%8==trace[:,w]%8)[:,t<=s[:,None]])
    assert np.all((trace[:,2]==trace[:,3])[:,t<=s[:,None]])
    assert np.all((trace[:,2]%8==trace[:,3]%8)[:,t<=s[:,None]+1])
    return dict(old=old.astype('uint8'),new=new.astype('uint8'),onset=s.astype('uint8'),
                truth=truth.astype('uint8'),bits=np.packbits(signals,axis=-1)[...,0],
                trace=trace,proposals=(prop[...,0]+8*prop[...,1]).astype('uint8'))


def windows(raw):
    s=raw['onset']
    n=len(s)
    r=np.arange(n)[:,None]
    idx=s[:,None]+np.arange(6)
    a=raw['trace']%8
    phase=raw['truth'][:,r,idx]
    acts=a[:,:,r,idx]
    prop=raw['proposals'][:,r,idx]
    previous=a[:,:,r,idx-1]
    return acts,phase,prop%8,prop//8,raw['new'][:,None],raw['old'][:,None],previous


def ratio(a,b):
    return float(a[b].mean()) if b.any() else None


def analyze(seed,label,arrays):
    acts,phase,l,r,new,old,previous=[np.concatenate(v,axis=-2) for v in zip(*(windows(z) for z in arrays))]
    hits=acts==phase
    n=len(old)
    out=[]
    for i,k in enumerate(POLICY):
        for j,name in enumerate(WORLDS):
            v=hits[i,j]
            out.append(dict(seed=seed,p=label,policy=k,world=name,hit=v.mean(),
                            delay=np.where(v.any(1),v.argmax(1),6).mean(),miss=(~v.any(1)).mean(),
                            switches=(acts[i,j]!=previous[i,j]).mean(),
                            post=v[:,2:].mean(),new=(acts[i,j,:,2:]==new).mean(),
                            informative=((acts[i,j,:,1:2]==old)|(acts[i,j,:,1:2]==new)).mean()))
    pick=(acts[0]==r)&(r!=l)
    hl,hr=l==phase,r==phase
    harm=(hr&~hl)[:2]
    helpful=(hl&~hr)[:2]
    u,v=ratio(pick[:2],harm),ratio(pick[:2],helpful)
    gate=harm.sum()>=100 and helpful.sum()>=100 and u-v>=.20 and v<=.30
    stable_loss=(hits[1,0].mean()-hits[0,0].mean())
    info=((acts[0,2,:,1:2]==old)|(acts[0,2,:,1:2]==new)).mean()
    pair_gain=(acts[0,3,:,2:]==new).mean()-(acts[0,2,:,2:]==new).mean()
    pair_loss=(hits[1,2,:,2:].mean()-hits[0,2,:,2:].mean())
    effects=dict(seed=seed,p=label,harm=int(harm.sum()),help=int(helpful.sum()),
                 choose_at_harm=u,choose_at_help=v,gate=bool(gate),stable_loss=stable_loss,
                 forced_long_delta=(hits[0,:2].mean()-hl[:2].mean()),
                 forced_short_delta=(hits[0,:2].mean()-hr[:2].mean()),
                 neither=(~hl[:2]&~hr[:2]).mean(),
                 false_abandonment=(pick[0]&hl[0]&~hr[0]).mean(),
                 informative=info,paired_gain=pair_gain,paired_loss=pair_loss,
                 paired=bool(pair_gain>=.25 and pair_loss<=.05))
    if len(arrays)>1:
        m=n//len(arrays)
        random=rng(seed,0,8)
        draws=random.integers(m,size=(5000,len(arrays),m))+m*np.arange(len(arrays))[None,:,None]
        ok=stable_loss<=.05
        for rule,threshold in (('long',.1),('two',.02),('next',.02)):
            d=hits[0,1].mean(1)-hits[POLICY.index(rule),1].mean(1)
            lo,hi=np.quantile(d[draws].mean((1,2)),[.025,.975])
            effects.update({rule+'_gain':d.mean(),rule+'_low':lo,rule+'_high':hi})
            ok=ok and d.mean()>=threshold and lo>0
        effects.update(practical=bool(ok),primary=bool(ok and gate))
    return out,effects


def table(path,rows,check):
    if check:
        with path.open() as f:
            if list(csv.DictReader(f))!=[{k:str(v) if v is not None else '' for k,v in row.items()} for row in rows]:
                raise ValueError(path)
    else:
        with path.open('w',newline='') as f:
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
    seeds,train,n,steps=((7799,),80,32,8) if smoke else (SEEDS,4096,512,900)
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
              primary=all(d['primary'] for d in decisions),paired=all(d['paired'] for d in decisions))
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
