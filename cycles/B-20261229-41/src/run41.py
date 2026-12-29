"""Generate new paired histories. Evaluation scores are computed separately."""
from pathlib import Path
import sys,csv,hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import expit
import agent41 as model

ROOT=Path(__file__).resolve().parents[1]
P40=ROOT.parent/'B-20261229-40'
sys.path.insert(0,str(P40/'src'))
from run40 import Adam,read,save,same,warm,PARENT as P39,model as previous

T,N,W=64,512,20
BATCH,ROUNDS=192,36
ARMS=['B41','B40','zero','cut','circle']
SCENES=['ABA','ABC','ABB','false_negative','false_positive']
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))

def environment(rng,n,g,train):
    abc=rng.random((n,g)).argsort(1)[:,:3].astype('int8')
    s=rng.integers(2,11,n) if train else rng.integers(3,9,n)
    r=s+(rng.integers(18,33,n) if train else rng.integers(22,31,n))
    a,b,c=abc.T[:,:,None]
    t=np.arange(T)
    common=np.where(t<s[:,None],a,b)
    worlds=np.stack([np.where(t<r[:,None],common,last) for last in (a,c,b)])
    if train:
        worlds=np.concatenate([worlds,np.broadcast_to(a,(1,n,T))])
        worlds=worlds[rng.integers(4,size=n),np.arange(n)]
    return abc,s,r,worlds

def train(seed,g,old):
    rng=np.random.default_rng([seed,410])
    net=model.initialize(rng)
    opt=Adam()
    digest=hashlib.sha256()
    curve=[]
    for epoch in range(ROUNDS):
        abc,_,_,loc=environment(rng,BATCH,g,True)
        a,y,m=warm(old,abc[:,0],g,rng)
        for t in range(T):
            z,cache=model.predict(net,a,y,m)
            coin=rng.random(BATCH)
            act=np.where(coin<.20,rng.integers(g,size=BATCH),
                         np.where(coin<.30,m.argmax(1),z.argmax(1)))
            out=(rng.random(BATCH)<np.where(act==loc[:,t],.85,.02)).astype('int8')
            lr=.009*(1-.85*(epoch*T+t)/(ROUNDS*T))
            curve.append(model.learn(net,opt,lr,z,cache,act,out))
            a=np.column_stack([a[:,1:],act.astype('int8')])
            y=np.column_stack([y[:,1:],out])
            digest.update(a[:,-1].tobytes()+out.tobytes())
    return net,np.array(curve),np.frombuffer(digest.digest(),dtype='uint8')

def decide(net,prev,arm,a,y,m):
    if arm=='circle':
        # Continue after a success, and allow one miss immediately after success.
        again=(y[:,-1]==1)|((y[:,-2]==1)&(a[:,-1]==a[:,-2]))
        return (a[:,-1]+(~again))%m.shape[1],None
    if arm=='B40':
        base,q,_=previous.predict(prev,a,y,m)
        scores=base+5*q*m
    else:
        scores,_=model.predict(net,a,y,m)
    return scores.argmax(1),scores

def simulate(net,prev,arm,scene,start,m,tape,loc,A,r):
    a0,y0=start
    a,y=(np.empty((N,W+T),'int8') for _ in range(2))
    a[:,:W],y[:,:W]=a0,y0
    tried=np.zeros(N,bool)
    ix=np.arange(N)
    for t in range(T):
        h=slice(t,t+W)
        vis=m
        if arm=='zero':
            vis=np.zeros_like(m)
        if arm=='cut':
            vis=m*(t<r[:,None])
        act,_=decide(net,prev,arm,a[:,h],y[:,h],vis)
        out=tape[ix,t,act]>(act!=loc[:,t]).astype('int8')
        first=(act==A)&(t>=r)&~tried
        if scene in ('false_positive','false_negative'):
            out[first]=scene=='false_positive'
        tried|=first
        a[:,W+t]=act
        y[:,W+t]=out
    log=a[:,W:]+16*y[:,W:]
    if scene!='ABC':
        return log,None
    # Counterfactual replay is off-policy and never enters a real history.
    eligible=(a[:,W:]==A[:,None])&(np.arange(T)>=r[:,None])
    idx=np.where(eligible.any(1),eligible.argmax(1),T)
    take=ix[idx<r+8]
    times=idx[take,None]+1+np.arange(W)
    aa=a[take[:,None],times]
    yy=y[take[:,None],times]
    vis=m[take] if arm not in ('zero','cut') else np.zeros_like(m[take])
    twin=np.full((N,2,2),-1.,dtype=float)
    for bit in (0,1):
        yy[:,-1]=bit
        choice,scores=decide(net,prev,arm,aa,yy,vis)
        twin[take,bit,0]=choice
        if scores is not None:
            twin[take,bit,1]=expit(scores[np.arange(len(take)),A[take]])
    return log,twin

def test(seed,g,old,prev,net):
    rng=np.random.default_rng([seed,411])
    abc,s,r,loc=environment(rng,N,g,False)
    a,y,m=warm(old,abc[:,0],g,rng)
    u=rng.random((N,T,g))
    tape=(u<.02).astype('int8')+(u<.85).astype('int8')
    data=dict(abc=abc,s=s,r=r,loc=loc,warm_act=a,warm_y=y,memory=m,tape=tape)
    for k,scene in enumerate(SCENES):
        trials=[simulate(net,prev,arm,scene,(a,y),m,tape,loc[k%3],abc[:,0],r)
                for arm in ARMS]
        data['log_'+scene.lower()]=np.stack([v for v,_ in trials])
        if k==1:
            data['twins']=np.stack([v for _,v in trials])
    return data

def job(args):
    row,mode=args
    seed,g=int(row['seed']),int(row['g'])
    par=[P39/f'artifacts/clock_{seed}.zip',P40/f'artifacts/memory_{seed}.zip']
    saved=[read(p) for p in par]
    assert all(header['row']==row for header,_ in saved)
    old={k:saved[0][1][k][0] for k in ('w','b','v','c')}
    prev={k:saved[1][1][k] for k in ('u','b','v','d')}
    meta=dict(row=row,arms=ARMS,scenes=SCENES,parents=[hashlib.sha256(p.read_bytes()).hexdigest() for p in par])
    path=ROOT/f'artifacts/reject_{seed}.zip'
    net,curve,signature=train(seed,g,old)
    data=dict(**net,curve=curve,signature=signature,**test(seed,g,old,prev,net))
    if mode=='fit':
        save(path,meta,data)
    h,record=read(path)
    assert h==meta
    same(data,record)
    return f'{seed} {mode} OK {len(data)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(job,[(row,mode) for row in COHORT]):
            print(report,flush=True)
