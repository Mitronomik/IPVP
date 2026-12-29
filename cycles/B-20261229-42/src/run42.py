"""Main simulation and acquisition. All scoring is outside this module."""
import sys,csv,hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import expit
import agent42 as agent
ROOT=Path(__file__).resolve().parents[1]
P41=ROOT.parent/'B-20261229-41'
sys.path.insert(0,str(P41/'src'))
from run41 import read,save,same,Adam,P39,warm,environment,model as finder,N,T,W
COHORT=list(csv.DictReader((ROOT/'audit/cohort.csv').open()))
BATCH,STEPS,SAMPLES=256,4000,48
REGIMES=[(.60,False),(.75,False),(.95,False),(.60,True)]
COSTS=[.04,.36]

def schedule(rng,r,q,none,slot,invert):
    # Conditional on first +. Echo noise never reads the current state.
    n=len(r)
    p=r*q+(1-r)*(1-q)
    useful=(slot[:,None]==np.arange(2))&~none[:,None]
    p1=np.where(useful,q[:,None],p[:,None])
    p0=np.where(useful,1-q[:,None],p[:,None])
    p1=np.where(invert[:,None],1-p1,p1)
    p0=np.where(invert[:,None],1-p0,p0)
    # Independent historical episodes per port, represented by exact counts.
    num=rng.binomial(SAMPLES,r[:,None],size=(n,2))
    hits=rng.binomial(num,p1)
    wrong=rng.binomial(SAMPLES-num,p0)
    count=np.stack([SAMPLES-num-wrong,wrong,num-hits,hits],axis=-1).astype('int8')
    truth=rng.random(n)<r
    signals=(rng.random((n,2))<np.where(truth[:,None],p1,p0)).astype('int8')
    return count,truth,signals

def read_one(action,signals):
    bought=action>0
    bit=np.zeros(len(action),'int8')
    bit[bought]=signals[np.flatnonzero(bought),action[bought]-1]
    return bit

def train(seed):
    rng=np.random.default_rng([seed,420])
    belief=agent.initialize(rng,10,1)
    policy=agent.initialize(rng,9,3)
    bo,po=Adam(),Adam()
    curve=[]
    digest=hashlib.sha256()
    ix=np.arange(BATCH)
    empty=np.zeros(BATCH,'int8')
    for t in range(STEPS):
        r=rng.uniform(.5,.99,BATCH)
        q=rng.uniform(.78,.94,BATCH)
        c=rng.uniform(0,.40,BATCH)
        cnt,truth,signals=schedule(rng,r,q,rng.random(BATCH)<.2,
                                   rng.integers(2,size=BATCH),rng.random(BATCH)<.5)
        x=agent.past(cnt)
        values,pc=agent.valuation(policy,x,c)
        explore=rng.random(BATCH)<(.85-.5*t/STEPS)
        action=np.where(explore,rng.integers(3,size=BATCH),values.argmax(1))
        bit=read_one(action,signals)
        inp=np.vstack([agent.report(x,empty,empty),agent.report(x,action,bit)])
        z,bc=agent.forward(belief,inp)
        pred=expit(z[:,0])
        decision=pred[BATCH:]>=.5
        # The binary payoff before fee resolves the state after the decision.
        correct=(decision==truth)
        observed=np.where(correct,decision,~decision)
        reward=correct.astype(float)-c*(action!=0)
        error=values[ix,action]-reward
        delta=np.zeros_like(values)
        delta[ix,action]=error/BATCH
        lr=.004*(1-.92*t/STEPS)
        agent.step(policy,po,pc,delta,lr)
        target=np.tile(observed,2)
        agent.step(belief,bo,bc,((pred-target)/(2*BATCH))[:,None],lr)
        curve.append([np.mean((pred-target)**2),np.mean(error**2),reward.mean(),(action!=0).mean()])
        digest.update(np.column_stack([action,bit,decision,correct]).astype('int8').tobytes())
    arrays={name+'_'+k:v for name,net in [('belief',belief),('policy',policy)] for k,v in net.items()}
    return belief,policy,dict(**arrays,curve=np.array(curve),signature=np.frombuffer(digest.digest(),dtype='uint8'))

def search(seed,g,old,net):
    rng=np.random.default_rng([seed,421])
    abc,s,r,worlds=environment(rng,N,g,False)
    a0,y0,m=warm(old,abc[:,0],g,rng)
    u=rng.random((N,T,g))
    tape=(u<.02).astype('int8')+(u<.85).astype('int8')
    a,y=a0.copy(),y0.copy()
    prefix=np.full((N,T),-1,'int8')
    first=np.full(N,-1)
    for t in range(int(r.max()+8)):
        action=finder.predict(net,a,y,m)[0].argmax(1)
        at=(action==worlds[2,:,t])&(t<r)
        bit=tape[np.arange(N),t,action]>(~at).astype('int8')
        valid=(first<0)&(t<r+8)
        now=valid&(t>=r)&(action==abc[:,0])
        first[now]=t
        bit[now]=True
        prefix[valid,t]=action[valid]+16*bit[valid]
        a=np.column_stack([a[:,1:],action.astype('int8')])
        y=np.column_stack([y[:,1:],bit.astype('int8')])
    return dict(abc=abc,s=s,r=r,tape=tape,warm_act=a0,warm_y=y0,memory=m,prefix=prefix,first=first)

def evaluate(belief,policy,cnt,signals):
    x=agent.past(cnt)
    prior=agent.prior(belief,x)
    values=np.stack([agent.valuation(policy,x,np.full(len(x),price))[0] for price in COSTS])
    action=values.argmax(2).astype('int8')
    # Only after the choice can the network receive one selected answer.
    chosen=np.stack([read_one(act,signals) for act in action])
    after=np.stack([agent.posterior(belief,x,act,bit) for act,bit in zip(action,chosen)])
    # Off-policy replays of each possible single answer, never used for acquisition.
    cf=np.stack([[agent.posterior(belief,x,np.full(len(x),port),np.full(len(x),bit))
                  for bit in (0,1)] for port in (1,2)])
    return dict(prior=prior,values=values,action=action,chosen=chosen,after=after,cf=cf)

def check_cases(seed,belief,policy,ok):
    rng=np.random.default_rng([seed,422])
    slot=rng.integers(2,size=N,dtype='int8')
    invert=rng.random(N)<.5
    records=[]
    for rel,absent in REGIMES:
        cnt,state,bits=schedule(rng,np.full(N,rel),np.full(N,.86),np.full(N,absent),slot,invert)
        altered=cnt.copy()
        # Shuffle associations while retaining both marginal counts exactly.
        pos=cnt[:,:,2]+cnt[:,:,3]
        ones=cnt[:,:,1]+cnt[:,:,3]
        joint=rng.hypergeometric(ones,SAMPLES-ones,pos)
        altered[:]=np.stack([SAMPLES-pos-ones+joint,ones-joint,pos-joint,joint],axis=2)
        result=dict(history=cnt,state=state,bits=bits,shuffled=altered)
        for tag,h,y in [('',cnt,bits),('swap_',cnt[:,::-1],bits[:,::-1]),('null_',altered,bits)]:
            rec=evaluate(belief,policy,h[ok],y[ok])
            for k,v in rec.items():
                if tag and k not in ('prior','action','after'):
                    continue
                result[tag+k]=v
        records.append(result)
    return dict(slot=slot,invert=invert,**{k:np.stack([z[k] for z in records]) for k in records[0]})

def run(args):
    row,mode=args
    seed=int(row['seed'])
    parent=[P39/f'artifacts/clock_{seed}.zip',P41/f'artifacts/reject_{seed}.zip']
    saved=[read(p) for p in parent]
    assert all(header['row']==row for header,_ in saved)
    old={k:saved[0][1][k][0] for k in ('w','b','v','c')}
    path=ROOT/f'artifacts/confirm_{seed}.zip'
    meta=dict(row=row,regimes=[list(v) for v in REGIMES],costs=COSTS,
              parents=[hashlib.sha256(p.read_bytes()).hexdigest() for p in parent])
    belief,policy,weights=train(seed)
    trace=search(seed,int(row['g']),old,saved[1][1])
    cases=check_cases(seed,belief,policy,trace['first']>=0)
    d=dict(**weights,**trace,**cases)
    if mode=='fit':
        save(path,meta,d)
    h,data=read(path)
    assert h==meta
    same(d,data)
    return f'{seed} {mode} OK {len(d)} arrays {hashlib.sha256(path.read_bytes()).hexdigest()}'

if __name__=='__main__':
    mode=sys.argv[1]
    assert mode in ('fit','replay')
    with ProcessPoolExecutor(int(sys.argv[2])) as pool:
        for report in pool.map(run,[(row,mode) for row in COHORT]):
            print(report,flush=True)
