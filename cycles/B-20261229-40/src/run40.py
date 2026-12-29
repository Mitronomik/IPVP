"""Collect trajectories before scoring. No information about hidden boundaries in agent40."""
import csv,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import agent40 as model
ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent/'B-20261229-39'
sys.path[:0]=[str(PARENT/'src'),str(ROOT.parent/'B-20261228-15/src')]
from clock import forecast,Adam
from apparatus import read,save,same

COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
SCENES=['ABA','ABB','ABC','AAA','gap']
ARMS=['adaptive','off','quarter','half','full','cut','rotate','B39','stay']
N,T,W=512,52,20
BATCH,ROUNDS=192,32

def positions(rng,n,g,train):
    abc=rng.random((n,g)).argsort(1)[:,:3].astype('int8')
    s=rng.integers(2,11,n) if train else rng.integers(3,9,n)
    r=s+(rng.integers(16,32,n) if train else rng.integers(21,30,n))
    return abc,s,r

def worlds(abc,s,r):
    a,b,c=abc.T[:,:,None]
    j=np.arange(T)
    before=j<s[:,None]
    first=np.where(before,a,b)
    return np.stack([np.where(j<r[:,None],first,a),first,
                     np.where(j<r[:,None],first,c),np.broadcast_to(a,first.shape),
                     np.where(before|(j>=s[:,None]+2),a,-1)]).astype('int8')

def clock_scores(old,a,y,g):
    n,w=a.shape
    times=np.broadcast_to(w*g+np.arange(g),(n,g))
    return forecast(old,a+g*np.arange(w),y,times)

def warm(old,loc,g,rng):
    n=len(loc)
    tape=rng.random((n,W,g))<np.where(loc[:,None,None]==np.arange(g),.85,.02)
    a=np.empty((n,W),'int8')
    y=np.empty_like(a)
    for t in range(W):
        a[:,t]=clock_scores(old,a[:,:t],y[:,:t],g).argmax(1)
        y[:,t]=tape[np.arange(n),t,a[:,t]]
    return a,y,clock_scores(old,a,y,g)

def train(old,seed,g):
    rng=np.random.default_rng([seed,400])
    net=model.initialize(rng)
    opt=Adam()
    curve=[]
    digest=hashlib.sha256()
    ix=np.arange(BATCH)
    for epoch in range(ROUNDS):
        abc,s,r=positions(rng,BATCH,g,True)
        loc=worlds(abc,s,r)[rng.integers(5,size=BATCH),ix]
        a,y,m=warm(old,abc[:,0],g,rng)
        for t in range(T):
            base,q,cache=model.predict(net,a,y,m)
            u=rng.random(BATCH)
            greedy=(base+5*q*m).argmax(1)
            # Exploratory probes also cover the archived suggestion and its failures.
            choice=np.where(u<.28,rng.integers(g,size=BATCH),
                            np.where(u<.43,m.argmax(1),greedy))
            answer=(rng.random(BATCH)<np.where(choice==loc[:,t],.85,.02)).astype('int8')
            lr=.009*(1-.8*(epoch*T+t)/(ROUNDS*T))
            curve.append(model.update(net,opt,lr,cache,base,q,m,choice,answer))
            a=np.column_stack([a[:,1:],choice.astype('int8')])
            y=np.column_stack([y[:,1:],answer])
            digest.update(a[:,-1].tobytes()+answer.tobytes())
    return net,np.array(curve),np.frombuffer(digest.digest(),dtype='uint8')

def roll(net,old,arm,a0,y0,m,r,readings,monitor):
    n,g=m.shape
    a,y=(np.empty((n,W+T),'int8') for _ in range(2))
    a[:,:W],y[:,:W]=a0,y0
    trace=np.empty((n,T),'float32') if arm=='adaptive' else None
    ix=np.arange(n)
    for t in range(T):
        h=slice(t,t+W)
        j=W+t
        if arm=='B39':
            action=clock_scores(old,a[:,h],y[:,h],g).argmax(1)
        elif arm=='stay':
            action=(a[:,j-1]+1-y[:,j-1])%g
        else:
            base,q,_=model.predict(net,a[:,h],y[:,h],m)
            archive=m
            if arm=='adaptive':
                # Recorder samples a gate AFTER prediction. No monitor enters model.
                trace[:,t]=q[ix,monitor]
            elif arm=='cut':
                archive=m*(t<r[:,None])
            elif arm=='rotate':
                archive=np.where(t<r[:,None],m,np.roll(m,1,axis=1))
            else:
                q={'off':0.,'quarter':.25,'half':.5,'full':1.}[arm]
            action=(base+5*q*archive).argmax(1)
        a[:,j]=action
        y[:,j]=readings[ix,t,action]
    return a[:,W:],y[:,W:],trace

def test(net,old,seed,g):
    rng=np.random.default_rng([seed,401])
    abc,s,r=positions(rng,N,g,False)
    loc=worlds(abc,s,r)
    a,y,m=warm(old,abc[:,0],g,rng)
    u=rng.random((N,T,g))
    tape=(u<.02).astype('int8')+(u<.85).astype('int8')
    data=dict(abc=abc,s=s,r=r,loc=loc,warm_act=a,warm_y=y,memory=m,tape=tape)
    for k,name in enumerate(SCENES):
        readings=tape>np.where(loc[k,:,:,None]==np.arange(g),0,1)
        records=[]
        for arm in ARMS:
            ac,out,trace=roll(net,old,arm,a,y,m,r,readings,abc[:,0])
            records.append(ac+16*out)
            if trace is not None:
                data['gate_'+name.lower()]=trace
        data['log_'+name.lower()]=np.stack(records).astype('uint8')
    return data

def job(args):
    row,mode=args
    seed,g=int(row['seed']),int(row['g'])
    parent=PARENT/f'artifacts/clock_{seed}.zip'
    path=ROOT/f'artifacts/memory_{seed}.zip'
    info,arr=read(parent)
    assert info['row']==row and info['nets'][0]=='observed'
    old={k:arr[k][0] for k in ('w','b','v','c')}
    meta=dict(row=row,arms=ARMS,scenes=SCENES,parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest())
    net,curve,signature=train(old,seed,g)
    d=dict(**net,curve=curve,signature=signature,**test(net,old,seed,g))
    if mode=='fit':
        save(path,meta,d)
    h,data=read(path)
    assert meta==h
    same(d,data)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
