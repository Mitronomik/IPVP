"""Descriptive stress tests after primary results. See AFTER.md."""
from score import *
from audit import trace

def support(z):
    # z: episode x 6, exactly the forced primary prefixes up to any permutation.
    act=z%4;bad=z>=4
    return ((act[:,0]==act[:,2])&(act[:,1]==act[:,3])&(act[:,4]==act[:,5])&
            (act[:,0]!=act[:,1])&(act[:,0]!=act[:,4])&(act[:,1]!=act[:,4])&
            (bad[:,:2].sum(1)==1)&(~bad[:,2:5].any(1))&bad[:,5])
def histories():
    orders=np.array(sorted(set(itertools.permutations([0,0,1,1,2,2]))),dtype='i1')
    bits=np.array(list(itertools.product((0,1),repeat=3)))
    actions=np.repeat(orders,24,axis=0)
    target=np.tile(np.arange(3),720)
    on=np.tile(np.repeat(bits,3,axis=0),(90,1))
    first=(actions[:,:,None]==np.arange(3)).cumsum(1)-1
    occurrence=np.take_along_axis(first,actions[...,None],-1)[...,0]
    failure=(occurrence==np.take_along_axis(on,actions,1))&(actions!=target[:,None])
    assert (failure.sum(1)==2).all()
    z=actions+failure.astype('i1')*4
    unique,counts=np.unique(z,axis=0,return_counts=True)
    assert len(unique)==1080 and (counts==2).all()
    return z,target
def stress(arm,w,z,target):
    n=len(z);regime=np.repeat([True,False],n)
    early=np.tile(z,(2,1)).T
    x=obs(regime,arm);h=np.zeros((n*2,12))
    for t in range(6):
        h,y,_=step(restore(w),x[t],h)
        update(x,t,early[t]%4,np.where(early[t]>=4,-1,1),arm)
    h,y,_=step(restore(w),x[6],h)
    scores=[y[:,:3]]
    for i in range(3):
        q=np.full(2*n,i);update(x,6,q,np.ones(2*n),arm)
        x[7,:,:3]=np.eye(3)[q]
        _,y,_=step(restore(w),x[7],h)
        code=np.vstack((early,q,q*0))
        check_alt=trace(w,arm,'own',code,regime)[6:]
        assert np.allclose(check_alt,np.stack([scores[0],y[:,:3]]),atol=1e-10,rtol=0)
        scores.append(y[:,:3])
    pr=probs(np.stack(scores).reshape(4,2,n,3))
    a=pr.argmax(-1)
    if 'S' not in arm:assert (a[:,0]==a[:,1]).all()
    g=(a[0,0]==target)
    stable=a[1:,0]==target[None,:]
    changed=a[1:,1]==np.arange(3)[:,None]
    conflict=target[None,:]!=np.arange(3)[:,None]
    return pr,dict(single=g.mean(),triple=g.reshape(-1,3).all(1).mean(),
                   retain=stable[conflict].mean(),new=changed[conflict].mean(),
                   joint=(stable&changed)[conflict].mean(),agree=(stable&changed)[~conflict].mean())
def run():
    check()
    z,target=histories();stats=[];raw=[];counts=[];cycles=[]
    blocks=[read(f'block{b}') for b in BLOCKS]
    for arm in ARMS:
        temp=[]
        for i,s in enumerate(SEEDS):
            model=read(f'fit{arm}{s}')
            meta=dict(arm=arm,seed=s)
            train=model['selected'].transpose(0,2,1).reshape(-1,12)
            test=np.concatenate([d[arm][0,i,:7,:,0].reshape(7,-1).T for d in blocks])
            own=test[:,:6];a=own%4
            lost=own>=4
            ever=((a[...,None]==np.arange(3))&lost[...,None]).any(1)
            two=ever.sum(-1)==2
            true=np.tile(np.repeat(PERM[:,0],64),12)
            assert not ever[np.arange(len(true)),true].any()
            agree=[]
            for first in range(3):
                for direction in (1,-1):
                    alt=np.empty_like(a);alt[:,0]=first
                    for t in range(1,6):
                        alt[:,t]=(alt[:,t-1]+direction*lost[:,t-1])%3
                    # Exact match iff the policy and this rule agree all the way.
                    pct=(alt==a).all(1).mean()
                    agree.append(pct)
                    cycles.append(dict(**meta,first=first,direction=direction,whole=pct))
            same=(a[:,1:]==a[:,:-1])
            loss=lost[:,:-1]
            counts.append(dict(**meta,train=len(train),script_train=support(train[:,:6]).sum(),test=len(test),
                 script_test=support(own).sum(),wins=(~loss).sum(),stay=(same&~loss).sum(),
                 losses=loss.sum(),move=(loss&~same).sum(),best_cycle=max(agree),two=two.sum(),
                 use=((test[:,6]%4==true)&two).sum()))
            p,detail=stress(arm,model['path'][-1],z,target)
            temp.append(p);stats.append(dict(**meta,**detail))
        raw.append(temp)
    for i,arm in enumerate(ARMS):
        save(f'stress{arm}',prob=np.array(raw[i]),prefix=z,target=target)
    for name,data in [('stress_seed',stats),('stress',avg(stats,['arm'])),('support',counts),('cycles',cycles)]:
        write(name,data)
    print('1080 distinct forced histories; all logits cross-checked.')
if __name__=='__main__':run()
