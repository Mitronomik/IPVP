"""Saved evidence audit with alternative GRU algebra, direct likelihood and separate pair selection."""
from core import *
import json
from collections import defaultdict
eq=np.testing.assert_array_equal
check()
def get(name,**ids):
    row,=[r for r in tables[name] if all(r[k]==str(v) for k,v in ids.items())]
    return row
def match(row,**vals):
    for k,v in vals.items():
        if isinstance(v,str):assert row[k]==v,(k,row[k],v)
        else:assert abs(float(row[k])-v)<1e-12,(k,row[k],v)
def activate(h,x):
    U,b,V,d,A,e=weights
    pre=x@U[:4]+h@U[4:]+b
    z,r=np.split(.5*(1+np.tanh(.5*pre)),2,axis=-1)
    h=(1-z)*h+z*np.tanh(x@V[:4]+(h*r)@V[4:]+d)
    o=(h@A+e)[...,:2].argmax(-1)
    l=(h@D+jj)[...,:2].argmax(-1)
    return h,o,l
def select(name,h,x,o,l,swap):
    v=params[name]
    a=np.where(swap,l,o);b=np.where(swap,o,l)
    feats=np.concatenate([h if name not in 'UM' else np.zeros_like(h),x,(2*a-1)[...,None],(2*b-1)[...,None]],axis=-1)
    val=np.tanh(feats@v[:288].reshape(18,16)+v[288:304])@v[-17:-1]+v[-1]
    return np.logical_xor(val>0,swap),1/(1+np.exp(-val))
def input4(ptr,prev):
    u=ptr*2-1 if slot else np.ones_like(ptr)
    return np.stack([u,*prev],-1)
def feedback(p,action,win):
    return [p*2-1 if slot else np.ones_like(p),2*((p^action) if slot else action)-1,win*2-1]
def state(ok,good):
    return 'INSUFFICIENT' if not ok else 'PASS' if good else 'FAIL'
def paired(K):
    temp=read(f'templates{a}{K}')
    data=read(f'pair{a}{s}_{K}')
    ix=read(f'index{a}{s}_{K}')
    actions=temp['op'];N=len(actions)
    assert N==6*2**(K//2)*(32 if slot else 1)
    eq(actions[:,:4].sum(1),2);eq(actions[:,4::2]+actions[:,5::2],1)
    assert len(np.unique(actions,axis=0))==6*2**(K//2)
    assert len(np.unique(temp['word'],axis=0))==16
    h=np.zeros((N,16,12))
    odds=np.zeros((N,16))
    prev=[np.zeros_like(odds)]*3
    for t in range(5+K):
        ptr=np.broadcast_to(temp['p'][:,t,None],odds.shape)
        x=input4(ptr,prev)
        h,o,l=activate(h,x)
        if t<4+K:
            win=np.broadcast_to(temp['word'][:,t],odds.shape) if t<4 else np.ones_like(ptr)
            act=np.broadcast_to(actions[:,t,None],odds.shape)
            odds+=(1-2*act)*np.where(win,np.log(19/11),-np.log(9))
            prev=feedback(ptr,act,win)
    np.testing.assert_allclose(odds,temp['delta']*np.log(171/11),atol=1e-12)
    eq(x,data['inputs'][...,:4]);eq(2*o-1,data['inputs'][...,4]);eq(2*l-1,data['inputs'][...,5])
    if slot:o^=ptr;l^=ptr
    eq(data['o'],o);eq(data['l'],l)
    for mode in ('live','fixed'):
        b=o if mode=='live' else np.zeros_like(o)
        c=l if mode=='live' else np.ones_like(l)
        for k,r in enumerate('XZMU'):
            for j in (0,1):
                ch,q=select(r,h,x,b^ptr if slot else b,c^ptr if slot else c,j)
                eq(data[mode][k,j],np.where(ch,c,b))
                if r=='X':
                    pf=np.where(b==c,1-b,np.where((c if j else b)==0,1-q,q))
                    np.testing.assert_allclose(data[mode+'_pf'][j],pf,atol=1e-12,rtol=0)
    # Independent exhaustive enumeration within each exact action/pointer template.
    allp=np.array([(k,u,v) for k in range(N) for u in np.flatnonzero(odds[k]>np.log(4)) for v in np.flatnonzero(odds[k]<-np.log(4))])
    eq(allp.T,np.array([ix[q] for q in ('template','left','right')]))
    t,u,v=allp.T
    ok=(o[t,u]!=l[t,u])&(o[t,u]==o[t,v])&(l[t,u]==l[t,v])
    eq(ok,ix['same']&ix['conflict'])
    eq(data['inputs'][t[ok],u[ok]],data['inputs'][t[ok],v[ok]])
    targets=np.where(odds>1,1.,np.where(odds< -1,-1.,0.))
    pred=np.empty_like(targets)
    V0=np.concatenate([np.ones((*h.shape[:2],1)),h],axis=-1)
    for f in range(6):
        group=temp['fold']==f
        assert np.unique(actions[group,:4],axis=0).shape[0]==1
        use=(~group[:,None])&(targets!=0)
        coef=np.linalg.lstsq(np.vstack([V0[use],np.eye(13)[1:]]),np.r_[targets[use],np.zeros(12)],rcond=None)[0]
        np.testing.assert_allclose(data['coef'][f],coef,atol=1e-9,rtol=1e-9)
        pred[group]=V0[group]@coef
    eq(np.sign(data['score']),np.sign(pred))
    covered=len(np.unique(t[ok]));n=int(ok.sum())
    pr=(pred[t,u]>0)&(pred[t,v]<0)
    key=dict(arm=a,seed=s,K=K)
    match(get('support',**key),exact=n,covered=covered,probe_exact=pr[ok].mean() if n else '',probe_all=pr.mean(),
          probe_state=((pred*targets)[targets!=0]>0).mean())
    rates={}
    for mode in ('live','fixed'):
        sel=ok if mode=='live' else np.ones_like(ok)
        for k,r in enumerate('XZMU'):
            p=data[mode][k][:,t,u][:,sel];q=data[mode][k][:,t,v][:,sel]
            yes=(p==0)&(q==1)
            val=yes.all(0).mean() if sel.any() else ''
            match(get('pairs',**key,kind=mode,policy=r),correct=val,n=int(sel.sum()),change=(p!=q).any(0).mean() if sel.any() else '')
            if mode=='live':rates[r]=val
    return state(n>=12 and covered/N>=.1,n and rates['X']>.65 and rates['X']-rates['Z']>.05)
def free():
    z=read(f'free{a}{s}')
    codes=np.concatenate(z['game'],axis=-1)
    shadows=np.concatenate(z['shadow'],axis=-1)
    n,m,b=codes.shape[1:]
    h=np.zeros((n,m,b,12))
    odds=np.zeros((n,m,b))
    prev=[np.zeros_like(odds)]*3
    allhit=[];out=[]
    for t,bits in enumerate(codes):
        ptr=np.broadcast_to(Z['p'][t],odds.shape)
        x=input4(ptr,prev);h,oo,ll=activate(h,x)
        o,l=(oo^ptr,ll^ptr) if slot else (oo,ll)
        eq(bits%2,o);eq(bits>>1&1,l)
        choice=bits>>2&1
        eq(choice[0],0);eq(choice[1],1)
        for k,name in enumerate('XZMU',2):
            ch,_=select(name,h[k],x[k],oo[k],ll[k],Z['shift'][t])
            eq(choice[k],ch)
        eq(choice[6],(o[6]!=l[6])&(l[6]==desired) if t else 0)
        eq(choice[7],(o[7]!=l[7])&(abs(odds[7])>1e-9)&(l[7]==(odds[7]<0)))
        if t in (6,10):
            q=shadows[(t-6)//4]
            for j in [0,1]:
                ch,_=select('X',h[2,:2],x[2,:2],oo[2,:2],ll[2,:2],j)
                eq(q[j],np.where(ch,l[2,:2],o[2,:2]))
            groups=defaultdict(lambda:[[],[]])
            for w,y in zip(*np.where((o[2,:2]!=l[2,:2])&(abs(odds[2,:2])>np.log(4)))):
                key=(ptr[2,w,y],Z['p'][t-1,y],lastaddr[2,w,y],lastwin[2,w,y],o[2,w,y],l[2,w,y])
                sign=int(odds[2,w,y]<0)
                groups[key][sign].append(((w,y),int(q[:,w,y].sum())))
            total=hit=rev=na=nb=0;rates=[]
            for left,right in groups.values():
                lused=set();rused=set();k=ok=0
                for u,v in left:
                    for i,j in right:
                        if i[1]==u[1]:continue
                        k+=1;ok+=int(v==0 and j==2);rev+=int(v==2 and j==0)
                        lused.add(u);rused.add(i)
                if k:rates.append(ok/k)
                na+=len(lused);nb+=len(rused);total+=k;hit+=ok
            test=state(len(rates)>=2 and min(na,nb)>=50,total and hit/total>.65 and np.mean(rates)>.65)
            match(get('natural',arm=a,seed=s,step=t+1),pairs=total,hits=hit,reverse=rev,groups=len(rates),usedF=na,usedI=nb,status=test)
            out.append(test)
        act=np.where(choice,l,o)
        win=bits>>3
        lastaddr=act^ptr;lastwin=win
        right=(act==Y[t])
        eq(win,right|(Z['coin'][t]==1))
        allhit.append(right)
        desired=act[6]^(1-win[6])
        odds=odds+(1-2*act)*np.where(win,np.log(19/11),-np.log(9))
        prev=feedback(ptr,act,win)
    hit=np.stack(allhit)
    for k,p in enumerate('OHXZMUWP'):
        for j,w in enumerate(('F','I','noise','FI','IF')):
            match(get('games',arm=a,seed=s,policy=p,world=w),address=hit[:,k,j].mean(),late=hit[6:,k,j].mean(),reward=2*(codes[:,k,j]>>3).mean()-1)
    av=hit[:,:,:2].mean((0,2,3))
    gap=hit[:,2,:2].mean((0,2))-hit[:,4,:2].mean((0,2))
    return combined(out),state(True,av[2]-max(av[4:6])>.01 and min(gap)>=-.02)
def combined(seq):
    return 'FAIL' if 'FAIL' in seq else ('INSUFFICIENT' if 'INSUFFICIENT' in seq else 'PASS')
tables={k:rows(k) for k in ('support','pairs','natural','games','criteria')}
files=[read(f'held{x}') for x in range(0,12,3)]
Z={k:np.concatenate([v[k][j] for v in files for j in range(3)],axis=-1) for k in files[0]}
for b in range(6001,6013):
    data=tape(500,b,256)
    data['shift']=rng(501,b).integers(2,size=(12,256),dtype='i1')
    for key in Z:eq(data[key],files[(b-6001)//3][key][(b-6001)%3])
Y=np.stack([Z['noise']>=v for v in (.9,.1,.5,np.r_[np.full(6,.9),np.full(6,.1)][:,None],np.r_[np.full(6,.1),np.full(6,.9)][:,None])],1)
dec=json.loads(Path('results/decision.json').read_text())
for a in ARMS:
    slot=a=='Slot';passed=[]
    for s in SEEDS:
        weights=restore(read('weights')[a+str(s)])
        *_,D,jj=restore(read(f'fit{a}{s}')['new'])
        X,Z0=read(f'mix{a}{s}')['path'][-1]
        params=dict(X=X,Z=Z0,U=X,M=read(f'mask{a}{s}')['path'][-1])
        I=combined([paired(k) for k in (2,6)])
        II,III=free()
        match(get('criteria',arm=a,seed=s),I=I,II=II,III=III)
        if I==II==III=='PASS':passed.append(s)
        print(a,s,'all paired, both orders, probe signs, free actions and natural counts verified',flush=True)
    assert dec[a]==dict(passed=passed,strong=len(passed)>=4)
print('Verdicts verified')
