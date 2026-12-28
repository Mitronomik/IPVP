"""B31. The paired environment, shadow branches and post-decision audit."""
import sys
import copy
import numpy as np
from cohort import (parent,ROWS,PREV,path,prior,digest,draw,view,old_q,gates,train_gate,BUILD,SWITCH,
                    read,save,same)
from learner import fit,features,assign,evaluate_groups,update,forward

MODES='LPXTS'
TRAIN='LXTS'
A,B,C,D,E=1024,1536,3072,3584,4608


def simulate(seed,rep,practice,mode,arm,world):
    env,other,rotate,probe,judge,init,permute=[np.random.default_rng(s) for s in
        np.random.SeedSequence([seed,rep,int(practice),31]).spawn(7)]
    idx=env.integers(3,size=E)
    x=view(draw(env,E),idx,env.choice([-1,1],E),np.full(E,arm),arm)
    q=old_q(world,x)
    a=q.argmax(1).astype(np.int8)
    hidden=other.integers(2,size=E,dtype=np.int8)
    step=int(other.choice([-1,1]))
    noise=other.random(E)<.1
    context=other.normal(size=(E,6))
    if mode in 'LT':
        context[:,0]=np.abs(context[:,0])*(2*hidden-1)
    if mode=='P':
        context[:,0]=np.abs(context[:,0])*(2*hidden-1)*np.sign(context[:,1])
    if practice:
        rotation=np.eye(6)[rotate.permutation(6)]
    else:
        rot,tri=np.linalg.qr(rotate.normal(size=(6,6)))
        rotation=rot*np.sign(np.diag(tri))
    context=context@rotation
    if mode=='T': hidden[C:]=0
    if mode=='S': hidden[:]=0
    target=((2-idx+step*hidden)%3).astype(np.int8)
    u=features(x,a,context)
    log=dict(shift=np.array(step),rotation=rotation,old=a,truth=target,condition=hidden,flip=noise.astype(np.int8))
    return u,q,a,target,noise,log,probe,judge,init,permute


def play(action,target,noise):
    return np.logical_xor(action==target,noise).astype(np.int8)


def episode(seed,rep,mode,base,gate=None):
    arm,world,select,request=base
    practice=gate is None
    u,q,old,t,f,o,probe,judge,init,permute=simulate(seed,rep,practice,mode,arm,world)
    y=play(old[:B],t[:B],f[:B])
    same_start=copy.deepcopy(init)
    net,curve=fit(init,u[:A],y[:A])
    g=assign(net,u)
    past,rates,loss=evaluate_groups(old[:B],g[:B],y,A)
    o.update(**net,curve=curve,group=g,initial=y,past=past,rates=rates,loss=loss)
    if not practice:
        # The first decision uses only feedback before B. Shadow computations below are never fed back.
        p=gates(gate,loss)
        build=bool(p>=.5)
        legacy=gates(request,np.array([y[:256].mean(),((q[:256].max(1)-y[:256])**2).mean()]))
        o.update(request=np.array(p),build=np.array(int(build)),legacy=np.array(legacy),
                 masked=np.array(gates(gate,np.repeat(loss[0],2))))
    probe_a=probe.integers(3,size=C-B,dtype=np.int8)
    bit=play(probe_a,t[B:C],f[B:C])
    model=update(g[B:C],old[B:C],probe_a,bit)
    alt=model[g,old].argmax(1).astype(np.int8)
    side=judge.permutation(np.arange(D-C)%2).astype(np.int8)
    tested=np.where(side,alt[C:D],old[C:D])
    result=play(tested,t[C:D],f[C:D])
    comparison=np.array([result[side==j].mean() for j in (0,1)])
    adopt=gates(select,comparison)
    o.update(probe=probe_a,bit=bit,model=model,side=side,tested=tested,result=result,compare=comparison,
             select=np.array(adopt),alternative=alt[D:])
    if practice:
        who=judge.permutation(np.arange(E-D)%2).astype(np.int8)
        done=np.where(who,alt[D:],old[D:])
        pay=play(done,t[D:],f[D:])
        return dict(**o,pay_side=who,pay_action=done,pay_bit=pay,
                    gain=np.array(pay[who==1].mean()-pay[who==0].mean()-SWITCH))
    switch=build and bool(adopt>=.5)
    executed=alt[D:] if switch else old[D:]
    o.update(switch=np.array(int(switch)),swapped=np.array(gates(select,comparison[::-1])),
             executed=executed,feedback=play(executed,t[D:],f[D:]))
    # Control models on the same probes. Shuffle feedback only when fitting the class generator.
    shuffled,sc=fit(same_start,u[:A],permute.permutation(y[:A]))
    gs=assign(shuffled,u)
    direct,dc=fit(init,u[B:C],bit,probe_a)
    o.update({'shuf_'+k:v for k,v in shuffled.items()})
    o.update({'direct_'+k:v for k,v in direct.items()})
    o.update(shuf_curve=sc,direct_curve=dc,shuf_group=gs)
    pooled=update(np.zeros(C-B,dtype=np.int8),old[B:C],probe_a,bit)
    shuf=update(gs[B:C],old[B:C],probe_a,bit)
    last=old[D:]
    swapped=permute.permutation(g[D:])
    o['permuted']=swapped
    pred=dict(previous=q[D:],new=model[g[D:],last],pooled=pooled[0,last],shuffled=shuf[gs[D:],last],
              broken=model[swapped,last],direct=forward(direct,u[D:])[2])
    expected=np.full((E-D,3),.1)
    if mode=='X':
        # The active law is unobserved, with the episode's fixed displacement.
        orig=(t[D:]-int(o['shift'])*o['condition'][D:])%3
        expected[np.arange(E-D),orig]=.5
        expected[np.arange(E-D),(orig+int(o['shift']))%3]=.5
    else:
        expected[np.arange(E-D),t[D:]]=.9
    for name,prediction in pred.items():
        o[name+'_action']=prediction.argmax(1).astype(np.int8)
        o[name+'_mse']=np.array(((prediction-expected)**2).mean())
    return o


def batch(seed,base,gate=None):
    modes,n=(TRAIN,8) if gate is None else (MODES,10)
    ids=np.random.default_rng([seed,310,n]).permutation(n*len(modes))
    logs=[episode(seed,int(i%n),modes[i//n],base,gate) for i in ids]
    return dict(mode=np.array([MODES.index(modes[i//n]) for i in ids]),rep=ids%n,
                **{k:np.stack([r[k] for r in logs]) for k in logs[0]})


def run(i):
    row=ROWS[i]
    seed=row['seed']
    base=parent(i)
    train=batch(seed,base)
    advantage=train['select']*train['gain']-BUILD
    gate,history=train_gate(np.random.default_rng([seed,311]),train['loss'],advantage)
    exam=batch(seed,base,gate)
    result=dict(history=history,advantage=advantage)
    for name,d in [('practice',train),('exam',exam),('gate',gate)]:
        result.update({name+'_'+k:v for k,v in d.items()})
    return dict(**row,modes=MODES,arm=base[0],parent_sha256=digest(prior(PREV[i])),
                bounds=[A,B,C,D,E],practice=8,reps=10),result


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
