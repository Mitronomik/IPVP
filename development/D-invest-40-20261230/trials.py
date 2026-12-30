"""Fixed tests after locking weights. No learning."""
from model import *
REFS=('fixed','cycle','bayesKeep','bayesWipe','oracle')
MAIN=('G','B','Stay','Return')
STRONG=('B1','Return1','B2','Return2')
MODES=('own','swap','false','mix','key')
def networks():return itertools.product(ARMS,SEEDS)
def name(a,s):return a+str(s)
def make(b):
    coin=np.random.default_rng([2026123040,4,b]).integers(2,size=(12,64,3),dtype='i1')
    t=np.arange(12)[:,None];r=np.arange(7)
    is_a=(t<6)|(r==0)|((t>=9)&(r>=4))
    ids=np.where(is_a,0,np.array([0,0,1,2,0,1,2]))
    live=np.broadcast_to(PERM[np.arange(6)[None,:,None],ids[:,None,:]][...,None],(12,6,7,64))
    w=np.stack([coin[:,:,np.argsort(pm)] for pm in PERM],axis=1)
    y=np.where(live[...,None]==np.arange(3),1,w[:,:,None,:,:]*2-1).astype('i1')
    is_a=np.broadcast_to(is_a[:,None,:,None],live.shape)
    return coin,is_a.reshape(12,-1),live.reshape(12,-1),y.reshape(12,-1,3)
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
def native(a,w,is_a,pay,ids,first,lex):
    n=len(first);keys=tags(ids,lex);ix=np.arange(n)
    mem=np.zeros((n,2,6));h=np.zeros((n,9));out=[]
    for t in range(12):
        slot=np.where(is_a[t],first,1-first)
        h,y,_,_=forward(a,w,mem,keys,keys[ix,slot],h)
        assert np.isfinite(y).all()
        act=y[:,:3].argmax(1);reward=pay[t,ix,act]
        out.append(act+4*(reward<0));store(mem,slot,act,reward)
    return np.array(out,dtype='i1').reshape(12,6,7,64)
def grid():
    ids,first,k,q=np.indices((48,2,3,3)).reshape(4,-1)
    return dict(ids=ids,first=first,k=k,q=q)
def probes(a,w,lex,ids,first,k,q):
    n=len(q);ix=np.arange(n);keys=tags(ids,lex)
    mem=np.zeros((n,2,6));h=np.zeros((n,9));result={}
    for t in range(6):
        act=np.full(n,t//2)
        h=forward(a,w,mem,keys,keys[ix,first],h)[0]
        store(mem,first,act,np.where((k==act)|(t%2==1),1,-1))
    def branch(label,same,old,tail):
        m=mem.copy();state=h.copy()
        slot=first if same else 1-first
        for code in tail:
            state=forward(a,w,m,keys,keys[ix,slot],state)[0]
            store(m,slot,code%4,np.where(code<4,1,-1))
        now=first if old else 1-first
        modes=MODES if a in LEARN and label in MAIN else ('own',)
        if a in LEARN and label=='Return':modes+=('delete',)
        for mode in modes:
            if mode=='delete':
                m=m.copy();m[ix,first]=0
            _,y,_,alpha=forward(a,w,m,keys,keys[ix,now],state,mode)
            assert np.isfinite(y).all()
            result[mode+label]=y[:,:3]
            if alpha is not None:result['weight'+mode+label]=np.where(now==0,alpha,1-alpha)
    branch('G',True,True,[q,q])
    branch('B',False,False,[q,q])
    branch('Stay',False,False,[q,q,q])
    branch('Return',False,True,[q,q,q])
    for d in (1,2):
        bad=[4+(q+d)%3,4+(q-d)%3]
        branch('B'+str(d),False,False,bad)
        branch('Return'+str(d),False,True,bad+[q])
    return result
def main():
    check()
    g=grid();save('grid',**g)
    nets={(a,s):restore(a,read('fit'+name(a,s))['path'][-1]) for a,s in networks()}
    for (a,s),w in nets.items():
        out={}
        for lex in LEX:
            out.update({lex+k:v for k,v in probes(a,w,lex,**g).items()})
        save('probe'+name(a,s),**out)
    for b in BLOCKS:
        coin,ctx,live,pay=make(b)
        gen=np.random.default_rng([2026123040,5,b])
        ids,first=gen.integers(48,size=64),gen.integers(2,size=64)
        expand=lambda x:np.tile(x,42)
        d={}
        for lex in LEX:
            for (a,s),w in nets.items():
                d[lex+name(a,s)]=native(a,w,ctx,pay,expand(ids),expand(first),lex)
        post={}
        for ref in REFS:
            d[ref],p=reference(ref,ctx,live,pay)
            if p:post['post'+ref]=np.array(p)
        for z in d.values():
            assert (z[:6]==z[:6,:,:1]).all() and (z[:9,:,1:4]==z[:9,:,4:]).all()
        save('native'+str(b),**d,**post,coin=coin,ids=ids,first=first,live=live)
        print(b,len(d),'paths',flush=True)
if __name__=='__main__':main()
