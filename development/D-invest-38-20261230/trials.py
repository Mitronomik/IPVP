"""Fixed tests after locking weights. No learning."""
from model import *
REFS=('fixed','cycle','bayesKeep','bayesWipe','oracle')
def networks():
    return itertools.product(ARMS,CONDITIONS,SEEDS)
def key(a,m,s):return f'{a}{m}{s}'
def make(b):
    coin=random38(4,b).integers(2,size=(12,64,3),dtype='i1')
    t=np.arange(12)[:,None];r=np.arange(7)
    is_a=(t<6)|(r==0)|((t>=9)&(r>=4))
    ids=np.where(is_a,0,np.array([0,0,1,2,0,1,2]))
    live=np.broadcast_to(PERM[np.arange(6)[None,:,None],ids[:,None,:]][...,None],(12,6,7,64))
    w=np.stack([coin[:,:,np.argsort(pm)] for pm in PERM],axis=1)
    y=np.where(live[...,None]==np.arange(3),1,w[:,:,None,:,:]*2-1).astype('i1')
    is_a=np.broadcast_to(is_a[:,None,:,None],live.shape)
    return coin,is_a.reshape(12,-1),live.reshape(12,-1),y.reshape(12,-1,3)
def trajectory(w,arm,is_a,pay):
    x=obs(is_a);n=pay.shape[1];ix=np.arange(n)
    h=np.zeros((n,12));out=[]
    for t in range(12):
        h,y,_=step(w,x[t],h)
        assert np.isfinite(y).all()
        a=y[:,:3].argmax(1);reward=pay[t,ix,a]
        update(x,t,a,reward,arm)
        out.append(a+4*(reward<0))
    return np.array(out,dtype='i1').reshape(12,6,7,64)
def reference(name,is_a,live,pay):
    n=pay.shape[1];ix=np.arange(n);a=np.zeros(n,int)
    mass=np.ones((n,2,3));choices=[];history=[]
    for t in range(12):
        ctx=(~is_a[t]).astype(int)
        if name.startswith('bayes'):
            if t and name=='bayesWipe':mass[is_a[t]!=is_a[t-1]]=1
            history.append(mass/mass.sum(2,keepdims=True))
            a=mass[ix,ctx].argmax(-1)
        if name=='oracle':a=live[t]
        loss=pay[t,ix,a]<0
        choices.append(a+4*loss)
        if name=='cycle':a=(a+loss)%3
        if name.startswith('bayes'):mass[ix,ctx,a]*=np.where(loss,0.,2.)
    return np.array(choices,dtype='i1').reshape(12,6,7,64),history
def grid():
    order=np.array(sorted(set(itertools.permutations([0,0,1,1,2,2]))))
    act=np.repeat(order,72,axis=0)
    bits=np.array(list(itertools.product((0,1),repeat=3)))
    at=np.tile(np.repeat(bits,9,axis=0),(90,1))
    k=np.tile(np.arange(3),2160);q=np.tile(np.repeat(np.arange(3),3),720)
    occ=(act[:,:,None]==np.arange(3)).cumsum(1)-1
    pos=np.take_along_axis(occ,act[...,None],-1)[...,0]
    err=(pos==np.take_along_axis(at,act,1))&(act!=k[:,None])
    code=act+4*err
    seen=(order[:,:3]==order[:,3:]).all(1)
    assert seen.sum()==6 and (err.sum(1)==2).all()
    # Store only identical inputs once. key is six observed actions + q.
    unique,index=np.unique(np.column_stack([code,q]),axis=0,return_inverse=True)
    assert len(unique)==3240
    return dict(order=order,seen=seen,k=k,q=q,code=code,unique=unique,index=index.ravel())
def probes(w,arm,unique):
    # Shared recurrent prefixes, interventions only after last common step.
    n=len(unique);q=unique[:,6];z={}
    def run(h,x,t,a,context,erase=False,reset=False):
        xx=x[t].copy()
        if t>=6:xx[:,11]=context
        if erase:xx[:,5:8]=0
        g,y,_=step(w,xx,np.zeros_like(h) if reset else h)
        if a is not None:update(x,t,a%4,np.where(a>=4,-1,1),arm)
        return g,y[:,:3]
    x=obs(np.ones((12,n),bool));h=np.zeros((n,12))
    for t in range(6):h,_=run(h,x,t,unique[:,t],0)
    def branch(sequence,context=-1,erase=False):
        g=h;u=x.copy()
        for i,a in enumerate(sequence):g,_=run(g,u,6+i,a,context,erase)
        return g,u,6+len(sequence)
    def test(b,ctx,erase=False,reset=False):
        return run(*b,None,ctx,erase,reset)[1]
    z['G']=test(branch([q,q],1),1)
    z['B']=test(branch([q,q]),-1)
    for lag in (1,3,5):
        b=branch([q]*lag);suffix='' if lag==3 else str(lag)
        z['Stay'+suffix]=test(b,-1);z['Return'+suffix]=test(b,1)
        if lag==3:
            z['reset']=test(b,1,reset=True)
            if arm=='MS':
                z['late']=test(b,1,erase=True)
                z['erase']=test(branch([q]*3,erase=True),1,erase=True)
    for d in (1,2):
        bad=[4+(q+d)%3,4+(q-d)%3]
        z['errB'+str(d)]=test(branch(bad),-1)
        z['errReturn'+str(d)]=test(branch(bad+[q]),1)
    assert all(np.isfinite(v).all() for v in z.values())
    return z
def main():
    check()
    g=grid();save('grid',**g)
    nets={key(a,m,s):(a,restore(read('fit'+key(a,m,s))['path'][-1])) for a,m,s in networks()}
    for name,(a,w) in nets.items():
        save('probe'+name,**probes(w,a,g['unique']))
    for block in BLOCKS:
        coin,is_a,live,pay=make(block)
        z={name:trajectory(w,a,is_a,pay) for name,(a,w) in nets.items()}
        belief={}
        for name in REFS:
            z[name],p=reference(name,is_a,live,pay)
            if p:belief['post'+name]=np.array(p)
        for name,v in z.items():
            assert (v[:6]==v[:6,:,:1]).all(),name
            assert np.array_equal(v[:9,:,1:4],v[:9,:,4:]),name
        save('native'+str(block),**z,**belief,coin=coin,live=live)
        print(block,len(z),'policies',flush=True)
if __name__=='__main__':main()
