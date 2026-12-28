"""B32 matched worlds. Shadow branches share budgets and uniforms but never policy state."""
import sys
import numpy as np
from family import (PREV,ROWS,path,source,digest,read,save,same,load,simulate,gates,train_gate)
from method import HABIT,COST,unit,learn,response,synthesize,classify,calibrate,compare,predict
from scipy.special import expit
MODES='LPIXS'
PRACTICE='LIXS'
A,B,C,D,E,N=1536,4608,6144,7680,8192,9216


def world(seed,rep,practice,mode,base):
    arm,prior,*_=base
    # Two independent blocks from the original B31 simulator. Keep the same rotation within an episode.
    rng=np.random.default_rng([seed,rep,int(practice),320])
    keys=rng.integers(10**8,2**31,size=2)
    kind='P' if mode=='P' else 'L'
    blocks=[]
    for key in keys:
        x,_,a,_,_,log,*_=simulate(int(key),rep,practice,kind,arm,prior)
        blocks.append((x,a,log))
    rotation=blocks[0][2]['rotation']
    other=blocks[1][2]['rotation']
    blocks[1][0][:,-6:]=blocks[1][0][:,-6:]@other.T@rotation
    features=np.vstack([b[0] for b in blocks])
    old=np.concatenate([b[1] for b in blocks])
    h=2*np.concatenate([b[2]['condition'] for b in blocks])-1
    w=unit(np.r_[0.,rng.normal(size=6)])
    if mode in 'IS': w=HABIT.copy()
    if mode=='S': h[:]=1
    if mode=='X': w=np.zeros(7)
    assert features.shape==(N,13)
    # All exogenous draws are locked before any branch. Uniforms are common across paired policies.
    unif=rng.random(N)
    def score(i,j,v):
        return .5+.4*h[i:j]*(v@w)
    def observe(i,j,v):
        return (unif[i:j]<score(i,j,v)).astype(np.int8)
    return features,old,h,w,rotation,score,observe


def record(log,prefix,d):
    for k,v in d.items(): log[prefix+'_'+k]=v


def episode(seed,rep,mode,base,gate=None):
    practice=gate is None
    _,_,oldgate,judge=base
    x,a,h,w,rot,score,observe=world(seed,rep,practice,mode,base)
    rng=np.random.default_rng([seed,rep,int(practice),321])
    learner_seed,group_seed,first_seed=map(int,rng.integers(1,2**31,size=3))
    scout=unit(rng.normal(size=(B-A,7)))
    random=unit(rng.normal(size=7))
    start=unit(rng.normal(size=7))
    cal=unit(rng.normal(size=(D-C,7)))
    side=rng.permutation(np.arange(E-D)%2).astype(np.int8)
    pay_side=rng.permutation(np.arange(N-E)%2).astype(np.int8)
    unseen=unit(rng.normal(size=(N-E,7)))
    budget=unit(rng.normal(size=(C-B,7)))
    initial=observe(0,A,HABIT)
    init,g0=classify(first_seed,x[:A],a[:A],initial,x[C:])
    evidence=np.array([initial.mean(),gates(oldgate,init['loss'])])
    log=dict(initial=initial,evidence=evidence,side=side,hidden=h,w=w,rotation=rot,random=random)
    if not practice:
        p=gates(gate,evidence)
        search=bool(p>=.5)
        log.update(request=np.array(p),search=np.array(int(search)),
                   masked=np.array(gates(gate,np.array([evidence[0],gate['mean'][1]]))))
    # Separate shadow stream even if a search was not requested. No route back to the request.
    bit=observe(A,B,scout)
    m=learn(learner_seed,x[A:B],scout,bit)
    route=synthesize(m,x[A:B],start)
    record(log,'scout',m)
    log.update(scout_bit=bit,route=route)
    calibration=observe(C,D,cal)
    log['calibration']=calibration
    def branch(name,signal):
        if name=='habit':
            net,g=init,g0
        else:
            y=observe(B,C,signal)
            log[name+'_bit']=y
            net,g=classify(group_seed,x[B:C],a[B:C],y,x[C:])
        table=calibrate(g[:D-C],cal,calibration)
        record(log,name,dict(**net,groups=g,table=table))
        action=unit(table[:,1:])[g[E-C:]]
        if name in ('habit','designed'):
            outcome=compare(table,g[D-C:E-C],side,lambda v:observe(D,E,v),judge)
            record(log,name,outcome)
            accept=bool(outcome['accept']>=.5)
        else:
            accept=True
        if not practice:
            pred=predict(table,g[E-C:],unseen)
            log[name+'_mse']=np.array(np.mean((pred-score(E,N,unseen))**2))
            log[name+'_value']=np.array(score(E,N,action).mean())
        return action if accept else np.broadcast_to(HABIT,action.shape),accept
    habit,keep=branch('habit',HABIT)
    active,change=branch('designed',route[-1])
    if practice:
        pay=observe(E,N,np.where(pay_side[:,None],active,habit))
        gain=pay[pay_side==1].mean()-pay[pay_side==0].mean()-COST
        return dict(**log,pay_side=pay_side,pay=pay,gain=np.array(gain))
    final=active if search else habit
    chosen=route[-1] if search else HABIT
    log.update(adopt=np.array(int(change if search else keep)),feedback=observe(E,N,final),
               actual=np.array(score(E,N,final).mean()),baseline=np.array(score(E,N,HABIT).mean()),
               skip=np.array(score(E,N,habit).mean()),force=np.array(score(E,N,active).mean()),
               alignment=np.array(abs(chosen@w)),nearest=np.array(np.max(abs(scout@chosen))),
               random_alignment=np.array(abs(random@w)))
    # Controls change only their own inputs after the two actual decisions.
    perm=rng.permutation(len(bit))
    shuf=learn(learner_seed,x[A:B],scout,bit[perm])
    record(log,'shuf',shuf)
    trajectory=synthesize(shuf,x[A:B],start)
    log.update(shuf_route=trajectory,shuf_alignment=np.array(abs(trajectory[-1]@w)))
    branch('permuted',trajectory[-1])
    branch('random',random)
    pooled=calibrate(np.zeros(D-C,dtype=int),cal,calibration)
    pred=predict(pooled,np.zeros(N-E,dtype=int),unseen)
    prior_mse=np.mean((pred-score(E,N,unseen))**2)
    log['pooled_mse']=np.array(prior_mse)
    # Retain calibrated habitual groups on refusal. On a rejected model use the pooled predictor.
    revised=log['designed_mse'] if search else log['habit_mse']
    log['effective_mse']=revised if log['adopt'] else log['pooled_mse']
    extra=observe(B,C,budget)
    model_all=learn(learner_seed,x[A:D],np.vstack([scout,budget,cal]),np.r_[bit,extra,calibration])
    record(log,'full',model_all)
    log['full_extra']=extra
    for name,model in [('direct',m),('full',model_all)]:
        z=response(model,x[E:N])
        log[name+'_value']=np.array(score(E,N,unit(z)).mean())
        log[name+'_mse']=np.array(np.mean((expit(np.sum(z*unseen,axis=1))-score(E,N,unseen))**2))
    return log


def batch(seed,base,gate=None):
    modes,n=(PRACTICE,4) if gate is None else (MODES,8)
    order=np.random.default_rng([seed,322,n]).permutation(len(modes)*n)
    rows=[episode(seed,int(j%n),modes[j//n],base,gate) for j in order]
    return dict(mode=np.array([MODES.index(modes[j//n]) for j in order]),rep=order%n,
                **{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def run(i):
    row=ROWS[i]
    seed=row['seed']
    base=load(i)
    train=batch(seed,base)
    gate,history=train_gate(np.random.default_rng([seed,323]),train['evidence'],train['gain'])
    exam=batch(seed,base,gate)
    result=dict(history=history)
    for name,d in [('practice',train),('exam',exam),('gate',gate)]:
        record(result,name,d)
    return dict(**row,modes=MODES,arm=base[0],parent_sha256=digest(source(PREV[i])),
                bounds=[A,B,C,D,E,N],practice=4,reps=8,cost=COST),result


if __name__=='__main__':
    mode,index=sys.argv[1:]
    i=int(index)
    target=path(ROWS[i])
    if mode=='fit': assert not target.exists()
    meta,d=run(i)
    if mode=='fit': save(target,meta,d)
    else: assert mode=='verify'
    saved,arrays=read(target)
    assert meta==saved
    same(d,arrays)
    print(i,ROWS[i]['seed'],digest(target),'OK')
