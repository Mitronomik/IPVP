"""Frozen D43 policies under paired hidden changes and evidence interventions."""
from core import *
BLOCKS=range(3001,3013)
CUTS=(6,7,8)
DATES=(12,*CUTS)
REFS=('constant','switch','stable','mixture')
# first four worlds start with F optimal, next four with I, last is noise
t=np.arange(12)[:,None]
types=np.concatenate([t>=DATES,t<DATES],axis=1).astype('i1')
accuracy=np.c_[np.where(types,.1,.9),np.full(12,.5)]
def initial(w,a,p):
    return predict(w,a,p,np.zeros((len(p),12)),None)[1]
def predict(w,a,p,h,prev):
    h,y,_=step(w,features(a,p,prev),h)
    op=y[:,:2].argmax(1).astype('i1')
    if a=='Slot':op^=p
    return h,op,y[:,:2]
def compress(x):
    v,i=np.unique(x,return_inverse=True)
    i=i.reshape(x.shape).astype('u2' if len(v)<=65536 else 'u4')
    assert np.array_equal(v[i],x)
    return v,i
def refs(z,B):
    # All comparators see only their own outcomes. Candidate histories share common per-step factors of 20.
    shape=(9,len(B))
    m=np.broadcast_to([6,1,1,1]*2,shape+(8,)).copy().astype('i8')
    static=np.ones(shape+(2,),dtype='i8')
    out=[];post=[]
    prev=np.broadcast_to(B,shape)
    for j in range(12):
        def choose(weights,kind):
            f=weights[...,kind==0].sum(-1)
            i=weights[...,kind==1].sum(-1)
            return np.where(f==i,B,i>f).astype('i1'),f/(f+i)
        s,ps=choose(static,np.array([0,1]))
        d,pd=choose(m,types[j])
        op=np.stack([np.broadcast_to(B,shape),prev,s,d])
        live=(z['noise'][j]>=accuracy[j,:,None]).astype('i1')
        win=(op==live)|(z['coin'][j]==1)
        out.append(op+2*win.astype('i1'));post.append([ps,pd])
        prev=op[1]^((~win[1]).astype('i1'))
        for weights,kind,i0 in [(static,np.array([0,1]),2),(m,types[j],3)]:
            likelihood=np.where(op[i0,...,None]==kind,19,11)
            weights*=np.where(win[i0,...,None],likelihood,20-likelihood)
            assert weights.min()>0
    return np.stack(out),np.array(post)
def play(z,w,a,reader):
    n=z['p'].shape[1]
    h=np.zeros((9*n,12));prev=None;codes=[];pf=[]
    for j in range(12):
        p=np.tile(z['p'][j],9)
        h,op,y=predict(w,a,p,h,prev)
        truth=(z['noise'][j]>=accuracy[j,:,None]).astype('i1').reshape(-1)
        slot=p^op;win=((op==truth)|(np.tile(z['coin'][j],9)==1)).astype('i1')
        x,u,v=[np.tile(z[key][j],9) for key in ('x','y','ids')]
        src=np.where(slot,u,x)
        for rd in reader:np.testing.assert_array_equal(rd[v,x,u,slot],src)
        prev=(p,slot,2*win-1)
        codes.append((op+2*win+4*src).reshape(9,n))
        q=probs(y)
        pf.append((np.where(p,q[:,1],q[:,0]) if a=='Slot' else q[:,0]).reshape(9,n))
    code=np.stack(codes)
    for i,k in enumerate(CUTS,1):
        for j in (0,4):
            assert np.array_equal(code[:k,j],code[:k,i+j])
            assert np.array_equal(code[k,j]%2,code[k,i+j]%2)
    return code,*compress(np.stack(pf))
def grid(k):
    return list(itertools.product('AB',[0,1],'NCE'))
def diag(p,w,a,k):
    n=p.shape[1];L=k+(4 if k!=8 else 2)
    b=initial(w,a,p[0])
    target=[];orders=[];reward=[]
    for side,order,branch in grid(k):
        T=b^(side=='A')
        acts=np.stack([T^order^(j%2) for j in range(L)])
        rew=np.ones_like(acts)
        rew[k-4:k]=acts[k-4:k]==T
        if branch!='N':rew[k:k+2]=acts[k:k+2]==(T^(branch=='C'))
        orders.append(acts);reward.append(rew);target.append(T)
    actions=np.stack(orders,1);wins=np.stack(reward,1)
    h=np.zeros((n*12,12));prev=None;log=[]
    for j in range(L+1):
        ptr=np.tile(p[j],12)
        if j==k:
            # Drop the updates that would process the last E outcome and the first N outcome.
            # Resume by processing the last E outcome with the pointer at k+3 instead.
            skip=predict(w,a,np.tile(p[k+2],12),h.copy(),prev)[2].reshape(12,n,2)
        h,_,y=predict(w,a,ptr,h,prev)
        log.append(y.reshape(12,n,2))
        if j<L:prev=(ptr,actions[j].ravel()^ptr,2*wins[j].ravel()-1)
    y=np.stack(log)
    assert np.isfinite(y).all() and np.isfinite(skip).all()
    for i in range(0,12,3):
        for c in (1,2):
            assert np.array_equal(y[:k+1,i],y[:k+1,i+c])
            assert np.all((wins[:,i]!=wins[:,i+c]).sum(0)==1)
    return dict(p=p[:L+1],B=b,T=np.array(target),ops=actions,win=wins,y=y,skip=skip)
def run():
    check();weights=read('weights');rd=read('readers')
    for s in SEEDS:
        idx=rd['id%d'%s];_,_,x,y,i=np.indices(idx.shape)
        np.testing.assert_array_equal(idx,np.where(i,y,x))
        np.testing.assert_array_equal(idx,rd['logits%d'%s][...,:3].argmax(-1))
    nets={(a,s):restore(weights[a+str(s)]) for a,s in itertools.product(ARMS,SEEDS)}
    p=tape(45,3100,128)['p'][:11]
    for (a,s),w in nets.items():
        ptr=np.c_[p,1-p] if a=='Slot' else np.zeros((11,1),'i1')
        diagdata={}
        for k in (4,6,8):
            for name,val in diag(ptr,w,a,k).items():diagdata[name+str(k)]=val
        save(f'diag{a}{s}',**diagdata)
        print(a,s,'all diagnostic placements saved',flush=True)
    for b in BLOCKS:
        z=tape(45,b,256);r={}
        for B in [0,1]:
            code,post=refs(z,np.full(256,B,'i1'))
            r['ref%d'%B]=code
            r['v%d'%B],r['i%d'%B]=compress(post)
        save('world%d'%b,**z,**r)
        for a in ARMS:
            records={}
            for s in SEEDS:
                code,v,i=play(z,nets[a,s],a,rd['id%d'%s])
                records.update({'code%d'%s:code,'v%d'%s:v,'i%d'%s:i})
            save(f'free{a}{b}',**records)
        print(b,'paired worlds, prefix identities, controls and readers OK',flush=True)
if __name__=='__main__':run()
