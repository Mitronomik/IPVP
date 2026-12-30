"""D44. No training. Operations coded F=0 and I=1."""
from core import *
BLOCKS=range(2901,2913)
SCEN=('H','L','noise')
FREE=('native','F','I')
REFS=('alwaysB','alwaysA','switch','bayes','type')
WORDS=('wins','losses','lossWins','winLosses')
def bits(n):
    return ((np.arange(2**n)[:,None]>>np.arange(n-1,-1,-1))&1).astype('i1')
def unpack(y,p,a):
    raw=y.argmax(-1).astype('i1')
    return raw^p if a=='Slot' else raw
def initial(a,w,p):
    y=step(w,features(a,p),np.zeros((len(p),12)))[1][:,:2]
    return unpack(y,p,a)
def simulate(a,w,p,forced,reward_fn):
    h=np.zeros((p.shape[1],12));prev=None;log=[];ops=[];win=[]
    for t,ptr in enumerate(p):
        h,y,_=step(w,features(a,ptr,prev),h);y=y[:,:2]
        op=unpack(y,ptr,a)
        if t<len(forced):op=np.where(forced[t]<0,op,forced[t]).astype('i1')
        r=reward_fn(t,op);prev=(ptr,op^ptr,2*r-1)
        log.append(y);ops.append(op);win.append(r)
    log=np.stack(log);assert np.isfinite(log).all()
    return log,np.array(ops),np.array(win)
def pack(log):
    # Lossless compression of identical ordered logit pairs.
    vals,idx=np.unique(log.reshape(-1,2),axis=0,return_inverse=True)
    idx=idx.reshape(log.shape[:-1]).astype('u2' if len(vals)<=65536 else 'u4')
    assert np.array_equal(log,vals[idx])
    return dict(vals=vals,idx=idx)
def world(z):
    return (z['noise'][:,None,:]>=np.array([.9,.1,.5])[None,:,None]).astype('i1')
def refs(z):
    correct=world(z)
    out={}
    for b in (0,1):
        for nm in REFS:
            H=np.ones(correct.shape[1:],dtype=object);L=H.copy()
            op=np.full(correct.shape[1:],b,dtype='i1');codes=[];pp=[]
            for t,truth in enumerate(correct):
                if nm=='alwaysA':op[:]=1-b
                if nm=='type':op[0]=0;op[1]=1;op[2]=b
                if nm=='bayes':
                    pp.append((H/(H+L)).astype(float))
                    op=np.where(H==L,b,H<L).astype('i1')
                slot=op^z['p'][t];win=(op==truth)|(z['coin'][t]==1)
                codes.append(slot+2*np.where(slot,z['y'][t],z['x'][t])+8*(~win).astype('i1'))
                if nm=='bayes':
                    h=np.where(op,11,19);l=30-h
                    H*=np.where(win,h,20-h);L*=np.where(win,l,20-l)
                if nm=='switch':op^=(~win).astype('i1')
            out[nm+str(b)]=np.stack(codes)
            if pp:out['prior'+str(b)]=np.stack(pp)
    return out
def free(z,b,a,w,reader):
    n=z['p'].shape[1]
    truth=np.repeat(world(z),3,axis=1).reshape(12,-1)
    p=np.tile(z['p'],(1,9));coin=np.tile(z['coin'],(1,9))
    forced=np.repeat([-1,0,1]*3,n).reshape(1,-1)
    y,o,r=simulate(a,w,p,forced,lambda t,v:((v==truth[t])|(coin[t]==1)).astype('i1'))
    slots=o^p
    chosen=np.where(slots,np.tile(z['y'],(1,9)),np.tile(z['x'],(1,9)))
    for rd in reader:
        eq=rd[np.tile(z['ids'],(1,9)),np.tile(z['x'],(1,9)),np.tile(z['y'],(1,9)),slots]
        np.testing.assert_array_equal(eq,chosen)
    code=(slots+2*chosen+8*(1-r)).reshape(12,3,3,n)
    pr=probs(y)
    pf=(np.where(p,pr[...,1],pr[...,0]) if a=='Slot' else pr[...,0]).reshape(code.shape)
    B=initial(a,w,z['p'][0])
    for m in [code,pf]:
        np.testing.assert_array_equal(m[:,:,0],np.where(B,m[:,:,2],m[:,:,1]))
    np.testing.assert_array_equal(code[0,0,0]%2^z['p'][0],B)
    v,i=np.unique(pf,return_inverse=True)
    assert len(v)<=65536
    return code,v,i.reshape(code.shape).astype('u2')
def identical(a,w,s,prev):
    if a=='Rel':
        yield 'all',np.zeros((12,2048),dtype='i1'),bits(11).T
    else:
        p=bits(12).T
        for nm,word in zip(WORDS,[[1]*11,[0]*11,[0]+[1]*10,[1]+[0]*10]):
            yield nm,p,np.repeat(np.array(word,dtype='i1')[:,None],4096,1)
def replay(a,w,s,prev):
    for nm,ptr,r in identical(a,w,s,prev):
        n=ptr.shape[1];p=np.tile(ptr,(1,2));wins=np.tile(r,(1,2))
        forced=np.repeat([0,1],n)[None,:]
        y,op,_=simulate(a,w,p,forced,lambda t,v:wins[t] if t<11 else np.zeros_like(v))
        y=y.reshape(12,2,n,2);op=op.reshape(12,2,n)
        B=initial(a,w,ptr[0])
        if a=='Rel':
            np.testing.assert_array_equal(prev['reward'],r.T)
            old=prev[str(s)]
            now=y[:,B[0]].transpose(1,0,2)
            np.testing.assert_allclose(now,old,atol=1.e-12,rtol=0.)
            np.testing.assert_array_equal(now.argmax(2),old.argmax(2))
        save(f'replay{a}{s}_{nm}',B=B,p=ptr,rewards=r,op=op,**pack(y))
# Relative factor 0 means B, 1 means A. Target, early order, last operation, strength.
CELLS=list(itertools.product(range(2),range(2),range(2),range(4)))
def design(B):
    actions=[];wins=[]
    for target,first,last,m in CELLS:
        T=B^target;beg=B^first;end=B^last
        op=[beg,1-beg]+[np.zeros_like(B),np.ones_like(B)]*3+[1-end,end]
        op=np.array(op,dtype='i1')
        reward=np.ones_like(op)
        reward[8-2*m:8]=(op[8-2*m:8]==T).astype('i1')
        actions.append(op);wins.append(reward)
    return np.stack(actions,1),np.stack(wins,1)
def matched(a,w,s):
    ptr=bits(11).T if a=='Slot' else np.zeros((11,1),'i1')
    B=initial(a,w,ptr[0]);act,r=design(B)
    forced=act.reshape(10,-1);p=np.tile(ptr,(1,len(CELLS)))
    y,_,_=simulate(a,w,p,forced,lambda t,v:r[t].ravel() if t<10 else np.zeros_like(v))
    y=y.reshape(11,len(CELLS),len(B),2)
    op=unpack(y,p.reshape(y.shape[:-1]),a)
    for first,last in itertools.product(range(2),repeat=2):
        i,j=[CELLS.index((t,first,last,0)) for t in (0,1)]
        np.testing.assert_array_equal(y[:,i],y[:,j])
    save(f'match{a}{s}',B=B,p=ptr,cells=np.array(CELLS),forced=act,rewards=r,choice=op,**pack(y))
def run():
    check()
    weights=read('weights');prev=read('original');cache=read('readers')
    nets={(a,s):restore(weights[a+str(s)]) for a,s in itertools.product(ARMS,SEEDS)}
    for (a,s),w in nets.items():
        replay(a,w,s,prev)
        matched(a,w,s)
        print(a,s,'replay and balanced evidence complete',flush=True)
    for b in BLOCKS:
        z=tape(44,b,256)
        save(f'base{b}',**z,**refs(z))
        for a in ARMS:
            records={}
            for s in SEEDS:
                code,v,i=free(z,b,a,nets[a,s],cache['id'+str(s)])
                records.update({'code%d'%s:code,'v%d'%s:v,'i%d'%s:i})
            save(f'free{a}{b}',**records)
        print(b,'native, both first assignments and controls OK',flush=True)
if __name__=='__main__':run()
