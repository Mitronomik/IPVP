"""Generate twins. Plan both actions before any readout. Then execute on copies."""
from machine import *
ARMS=('free','random','single','first','oracle','useless','skip')
def menu(seed):
    rng=np.random.default_rng(seed+21)
    sign=rng.permutation(np.arange(W)%2)
    sleeves=rng.permutation(np.arange(W)%2)
    j=rng.random((W,4)).argsort(1)
    sw=rng.integers(2,size=(W,4))
    a=j+4*sw+8*sleeves[:,None]
    b=j+4*sw+8*(1-sleeves[:,None])
    left=a[:,:3]
    no=b[:,[0,1,3]].copy()
    right=no.copy();right[:,0]^=4
    first=rng.random((W,3)).argsort(1)
    last=rng.random((W,3)).argsort(1)
    bg=rng.integers(16,size=W)
    d=dict(sign=sign,left=np.take_along_axis(left,first,1),
           right=np.take_along_axis(right,last,1),blocked=np.take_along_axis(no,last,1),
           background=bg,random=rng.integers(9,size=W),rank=rng.random((W,9)).argsort(1),
           noise=36+rng.integers(2,size=(max(DELAYS),W)))
    return {k:v.astype('uint8') for k,v in d.items()}

def join(a,b):return np.repeat(a,3,1),np.tile(b,(1,3))
def correct(a,b):return (a%4==b%4)&(a//4%2!=b//4%2)
def proposal(net,plan,history,left,right,rank):
    h=net.walk(history)
    p=net.predict(h)[:,:2]
    u,v=join(left,right)
    def score(belief):
        x=features(np.broadcast_to(belief[:,None],(len(belief),9,2)),u,v)
        return plan.forward(x)[2]
    s=score(p)
    best=s.max(1)
    top=np.where(s==best[:,None],rank,100).argmin(1)
    return dict(pre=h,prior=p,scores=s,top=top.astype('uint8'),act=best>COST,
                zero=best>0,high=best>.10,neutral=score(np.full_like(p,.5)).max(1)>COST,
                certain=score((p>.5).astype(p.dtype)).max(1)>COST)

def use(net,h,record):
    state=h.copy()
    for r in record:
        k=r!=255
        if k.any():state[k]=net.walk(r[None,k],state[k])
    return state

def execute(net,prior,cmd,bg,law):
    # The environment sees the command after the policy has returned it.
    obs=np.full(cmd.shape,255,'uint8')
    for t,c in enumerate(cmd):
        k=c!=255
        obs[t,k]=4+c[k]+16*readout(bg[k],law[k],c[k])
    h=use(net,prior,obs)
    return obs,h,net.predict(h)[:,:2]

def experiment(i,net,plan):
    e=menu(seed_for(i))
    out={'env/'+k:v for k,v in e.items()}
    row=np.arange(W)
    u,v=join(e['left'],e['right'])
    good=correct(u,v)
    assert (good.sum(1)==1).all() and not correct(*join(e['left'],e['blocked'])).any()
    assert ((u//8)!=(v//8)).all()
    for grade,tag in enumerate(['weak','strong']):
        history=np.tile(2*grade+e['sign'],(4,1))
        planned=proposal(net,plan,history,e['left'],e['right'],e['rank'])
        blocked=proposal(net,plan,history,e['left'],e['blocked'],e['rank'])
        out[tag+'/history']=history
        out[tag+'/blocked']=blocked['scores']
        for k,r in planned.items():out[tag+'/'+k]=r
        # A single physical plan is shared by the twins. No hidden target in proposal().
        for arm in ARMS if grade==0 else ('free',):
            idx={'random':e['random'],'single':e['random'],'oracle':good.argmax(1),
                 'useless':np.where(~good,e['rank'],100).argmin(1)}.get(arm,planned['top'])
            cmd=np.stack([u[row,idx],v[row,idx]])
            if arm in ('first','single'):cmd[1]=255
            if arm in ('free','first','random','single'):cmd[:,~planned['act']]=255
            if arm=='skip':cmd[:]=255
            rec=[execute(net,planned['pre'],cmd,e['background'],e['sign']^flip) for flip in range(2)]
            out[tag+'/'+arm+'/cmd']=cmd
            for key,vals in zip(['obs','state','post'],zip(*rec)):
                out[tag+'/'+arm+'/'+key]=np.stack(vals)
            if arm=='free':
                for obs,h,p in rec:
                    copy=net.walk(history)
                    for event in obs:
                        keep=event!=255
                        if keep.any():copy[keep]=net.walk(event[None,keep],copy[keep])
                    assert np.array_equal(h,copy)
                    assert np.array_equal(p,net.predict(copy)[:,:2])
    return out

if __name__=='__main__':
    i=int(sys.argv[1]);g=seed_for(i);root=Path(sys.argv[2])
    net,plan=restore(root/f'learn_{g}.zip',i)
    out=experiment(i,net,plan)
    write(root/f'trial_{g}.zip',dict(index=i,seed=g,env=g+21,arms=list(ARMS),
          cost=COST,n=W,twins=['consistent','mistaken'],passive_replay='exact'),out)
    print(g,'paired tests saved',flush=True)
