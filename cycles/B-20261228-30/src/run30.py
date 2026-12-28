"""A separate simulator and a tree of factual and shadow trials for exact replay."""
import sys
import numpy as np
from lineage import ROWS,source,path,read,save,same,digest,draw,view,KEYS
from agent import old_q,new_q,refit,construct,evidence,gates,practice
MODES='SDRXT'
REPS=12


def scene(rng,n,mode,practice_mode,arm,after=False,far=False):
    idx=rng.integers(3,size=n)
    x=view(draw(rng,n),idx,rng.choice([-1,1],n),np.full(n,arm),arm)
    target=2-idx
    if mode=='D':
        lo,hi=(4.,5.) if far else ((1.,2.) if practice_mode else (2.4,3.5))
        x[:,:4]+=rng.uniform(lo,hi,(n,1))*rng.choice([-1,1],(n,1))
    if mode=='R' or (mode=='T' and not after):
        target=(target+1)%3 if practice_mode else idx
    if mode=='X':
        target=rng.integers(3,size=n)
    return x,target,rng.random(n)<.10


def perform(a,target,noise):
    return np.logical_xor(a==target,noise).astype(np.int8)


def trial(rng,s,old,new):
    x,t,f=s
    arm=rng.permutation(np.arange(len(x))%2)
    a=np.where(arm==0,old_q(old,x).argmax(1),new_q(new,x).argmax(1))
    y=perform(a,t,f)
    return arm,a,y,np.array([y[arm==j].mean() for j in range(2)])


def exam(s,predictions,decision,unpredictable=False):
    x,target,flip=s
    out={}
    for name,q in predictions.items():
        a=q.argmax(1)
        prob=np.full_like(q,.1)
        prob[np.arange(len(a)),target]=.9
        if unpredictable: prob.fill(.1+.8/3)
        out[name+'_action']=a.astype(np.int8)
        out[name+'_mse']=np.array(((q-prob)**2).mean())
    chosen=out['new_action'] if decision else out['old_action']
    return dict(**out,target=target.astype(np.int8),executed=chosen,feedback=perform(chosen,target,flip))


def episode(seed,mode,rep,parent,arm,controllers=None):
    train=controllers is None
    # Matched R/T exam seeds. They diverge only at the start of the randomized comparison.
    slot=MODES.index('R' if mode=='T' and not train else mode)
    rng=np.random.default_rng([seed,30,int(train),slot,rep])
    x,t,f=scene(rng,256,mode,train,arm)
    q=old_q(parent,x)
    a=q.argmax(1)
    y=perform(a,t,f)
    first=evidence(q,a,y)
    log=dict(notice=first,initial_action=a.astype(np.int8),initial_bit=y)
    if not train:
        request,select=controllers
        p=gates(request,first)
        build=bool(p>=.5)
        log.update(request=np.array(p),build=np.array(int(build)),
                   masked=np.array(gates(request,request['mean'])))
    # If the request was refused, all following construction and comparison data
    # belong to an offline shadow branch. No route back to the first decision.
    x,t,f=scene(rng,1536,mode,train,arm)
    a=rng.integers(3,size=len(x))
    y=perform(a,t,f)
    model=construct(x,a,y)
    log.update(**model,fit_action=a.astype(np.int8),fit_bit=y)
    branch,ta,ty,comparison=trial(rng,scene(rng,512,mode,train,arm,True),parent,model)
    log.update(side=branch.astype(np.int8),trial_action=ta.astype(np.int8),trial_bit=ty,compare=comparison)
    if train:
        *hist,rewards=trial(rng,scene(rng,1024,mode,train,arm,True),parent,model)
        return dict(**log,pay_side=hist[0].astype(np.int8),pay_action=hist[1].astype(np.int8),
                    pay_bit=hist[2],payout=rewards)
    take=gates(select,comparison)
    switched=build and bool(take>=.5)
    log.update(select=np.array(take),switched=np.array(int(switched)),swapped=np.array(gates(select,comparison[::-1])))
    future=scene(rng,1024,mode,train,arm,True)
    farther=scene(rng,1024,'D',train,arm,True,True)
    control=construct(x,a,rng.permutation(y))
    clone=refit(parent,x,a,y)
    for k,v in clone.items(): log['clone_'+k]=v
    for k,v in control.items(): log['permuted_'+k]=v
    xx=future[0]
    preds=dict(old=old_q(parent,xx),new=new_q(model,xx),shuf=new_q(control,xx),refit=old_q(clone,xx))
    result=exam(future,preds,switched,mode=='X')
    if mode=='D':
        far=exam(farther,dict(old=old_q(parent,farther[0]),new=new_q(model,farther[0])),switched)
        log.update(far_target=far['target'],far_executed=far['executed'],far_old=far['old_action'],far_new=far['new_action'])
    else:
        for k in ('target','executed','old','new'): log['far_'+k]=np.full(1024,-1,dtype=np.int8)
    return dict(**log,**result)


def batch(seed,n,parent,arm,controllers=None):
    rng=np.random.default_rng([seed,31,n])
    order=rng.permutation(n*5)
    rows=[episode(seed,MODES[i//n],i%n,parent,arm,controllers) for i in order]
    return dict(mode=order//n,rep=order%n,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def run(row):
    meta,d=read(source(row))
    arm=int(d['gate'][-1].argmax())
    assert arm!=0
    parent={k:d['trace_'+k][-1] for k in KEYS}
    seed=row['seed']
    data=batch(seed,30,parent,arm)
    request,select,h1,h2=practice(np.random.default_rng([seed,32]),data['notice'],data['compare'],data['payout'])
    check=batch(seed,REPS,parent,arm,(request,select))
    out=dict(build_history=h1,compare_history=h2)
    for name,group in [('practice',data),('exam',check),('request',request),('select',select)]:
        out.update({name+'_'+k:v for k,v in group.items()})
    return dict(**row,arm=arm,parent_sha256=digest(source(row)),modes=MODES,practice=30,reps=REPS),out


if __name__=='__main__':
    mode,index=sys.argv[1:]
    row=ROWS[int(index)]
    target=path(row)
    if mode=='fit': assert not target.exists()
    meta,data=run(row)
    if mode=='fit': save(target,meta,data)
    else: assert mode=='verify'
    saved,arrays=read(target)
    assert meta==saved
    same(data,arrays)
    print(index,row['seed'],digest(target),'OK')
