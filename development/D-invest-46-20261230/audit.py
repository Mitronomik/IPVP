"""Recompute the D46 data from saved histories with separate recurrence and event logic."""
from core import read,rows,check,tape,SEEDS,ARMS,np,Path
import json
from itertools import product
check()
eq=np.testing.assert_array_equal
def near(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0.)
params=read('weights')
def advance(a,s,ptr,prev,h):
    u,b,w,c,_,_=np.split(params[a+str(s)],[384,408,600,612,648])
    x=np.zeros((*ptr.shape,4))
    x[...,0]=2*ptr-1 if a=='Slot' else 1
    if prev is not None:
        p,o,r=prev
        x[...,1]=2*p-1 if a=='Slot' else 1
        x[...,2]=2*(p^o if a=='Slot' else o)-1
        x[...,3]=2*r-1
    v=np.concatenate([x,h],axis=-1)
    z,g=np.split(.5+.5*np.tanh((v@u.reshape(16,24)+b)/2),2,axis=-1)
    return (1-z)*h+z*np.tanh(np.concatenate([x,h*g],-1)@w.reshape(16,12)+c),x
def output(a,s,ptr,h):
    par=params[a+str(s)]
    y=h@par[612:648].reshape(12,3)+par[-3:]
    return (y[...,0]-y[...,1])*(1-2*ptr if a=='Slot' else 1)
def replay(a,s,p,op,r):
    h=np.zeros((*p.shape[1:],12));H=[];X=[];G=[]
    for j in range(len(p)):
        prev=None if j==0 else (p[j-1],op[j-1],r[j-1])
        h,x=advance(a,s,p[j],prev,h)
        H.append(h);X.append(x);G.append(output(a,s,p[j],h))
    return np.array(H),np.array(X),np.array(G)
def events(o,r):
    n=o.shape[1];isA=o!=o[0];j=np.zeros(n,int);weak=j.copy()
    # Direct integer likelihoods with shared denominator 20^t
    a=np.ones(n,dtype='i8');b=a.copy()
    for i in range(1,9):
        prob=np.where(isA[i-1],19,11)
        a*=np.where(r[i-1],prob,20-prob)
        b*=np.where(r[i-1],30-prob,prob-10)
        elig=isA[i-1]&~isA[i]&(r[i-1]==1)
        weak[elig&(weak==0)]=i+1
        j[elig&(j==0)&(a>=9*b)]=i+1
    kind=np.zeros(n,int);delay=kind.copy()
    for i in range(3,10):
        for lag in (3,2,1):
            use=(j==i)&isA[i+lag-1]
            delay[use]=lag
            kind[use]=1+(r[i-1:i+lag-1,use]==0).any(0).astype(int)
    return weak,j,kind,delay
def index(file,columns):
    arr=rows(file);out={tuple(r[c] for c in columns.split()):r for r in arr}
    assert len(out)==len(arr)
    return out
S=index('criteria','arm seed')
D=index('decoder','arm seed scope step probe')
J=index('joint','arm seed scope')
passed={a:[] for a in ARMS}
decisions=json.loads(Path('results/decision.json').read_text())
err=0
for a,s in product(ARMS,SEEDS):
    z=read(f'state{a}{s}');r=read(f'paths{a}{s}')
    p=z['p'];n=len(z['B']);B=z['B']
    eq(z['orders'][0]==z['orders'][1],z['group']==1)
    eq(z['op'][::2],z['orders']);eq(z['op'][1::2],1-z['orders'])
    eq(z['win'][:4,0],z['op'][:4]!=B);eq(z['win'][:4,1],z['op'][:4]==B)
    assert z['win'][:,2].all() and z['win'][4:].all()
    h,x,g=replay(a,s,np.repeat(p[:7,None],3,1),np.repeat(z['op'][:,None],3,1),z['win'])
    near(h,z['H']);eq(x,z['X']);near(g,z['gap']);eq(g<0,z['choices'])
    eq(B,g[0,0]<0)
    mask=((g[4,0]<0)!=B)&((g[6]<0)==B).all(0)
    eq(mask,z['eligible'])
    d=np.diff(params[a+str(s)][612:648].reshape(12,3)[:,:2],axis=1).ravel()
    Q=np.eye(12)-np.outer(d,d)/np.dot(d,d)
    checks={}
    for t0 in (5,7):
        y=z['label'];eq(y[0],2*B-1);eq(y[1],1-2*B)
        a0=z['H'][t0-1,:2]
        for name,f in [('hidden',a0),('input',x[t0-1,:2]),('logit',(-a0@d+params[a+str(s)][-3]-params[a+str(s)][-2])[...,None]),
                       ('null',a0@Q),('inert',y[...,None])]:
            pred=z[name+str(t0)]
            for fold in (0,1):
                m=z['group']==fold
                X=f[:,~m,:].reshape(-1,f.shape[-1]);Y=y[:,~m].ravel()
                mat=np.vstack([np.column_stack([np.ones(len(X)),X]),np.c_[np.zeros(X.shape[1]),.001*np.eye(X.shape[1])]])
                beta=np.linalg.lstsq(mat,np.r_[Y,np.zeros(X.shape[1])],rcond=None)[0]
                out=beta[0]+f[:,m]@beta[1:]
                np.testing.assert_allclose(out,pred[:,m],atol=2e-7,rtol=0)
                # If both classes cancel exactly in the normal equations, ridge has
                # unique zero solution. Verify the actual producer tie without rounding.
                if (X.T@Y==0).all() and Y.sum()==0:
                    eq(pred[:,m],np.zeros_like(out))
                    eq(z['coef'+name+str(t0)][fold],np.zeros(len(beta)))
                    print('Exact zero solution',a,s,t0,name,fold,'max |SVD|',abs(out).max())
                else:
                    eq(out>=0,pred[:,m]>=0)
            for scope,select in [('all',np.ones(n,bool)),('returned',mask)]:
                acc=((pred[:,select]>=0)==(y[:,select]>0)).mean()
                near(acc,float(D.pop((a,str(s),scope,str(t0),name))['accuracy']))
                if t0==7 and name=='hidden':checks[scope]=acc
    hh=r['states']
    near(hh[:3],h[-1])
    near(hh[3],hh[0]+(hh[1]-hh[0])@Q);near(hh[4],hh[1]+(hh[0]-hh[1])@Q)
    eq(hh[[5,6,7,8]],hh[[4,3,1,0]])
    eq(r['index'],[0,1,2,3,4,4,3,1,0])
    err=max(err,float(abs(r['error']).max()))
    # Unroll all paths individually in a vector batch, without the producer's shared-prefix tree.
    words=np.array(list(product([0,1],repeat=5)),dtype='i1')
    work=np.repeat(hh[:5,None],32,axis=1);acts=[]
    for t0 in range(6):
        pt=np.broadcast_to(p[6+t0],work.shape[:-1])
        gg=output(a,s,pt,work)
        expected=r['tree'][:,(2**t0-1)+(np.arange(32)//(2**(5-t0)))]
        near(gg,expected);eq(gg<0,expected<0)
        acts.append((gg<0)!=B)
        if t0<5:
            cur=np.broadcast_to(p[7+t0],pt.shape)
            work,_=advance(a,s,cur,(pt,(gg<0).astype('i1'),words[None,:,t0,None]),work)
    acts=np.array(acts)
    pos=acts[1:,:,-1].any(0)
    good=pos[0]&~pos[1]&~pos[2]
    for scope,sel in [('all',np.ones(n,bool)),('returned',mask)]:
        row=J.pop((a,str(s),scope))
        assert int(row['select_n'])==good[sel].sum()
        near(float(row['changed_A_B']),(acts[:,0]!=acts[:,1]).any((0,1))[sel].mean())
        near(float(row['words_A_B']),(acts[:,0]!=acts[:,1]).any(0)[:,sel].mean())
    ss=S[a,str(s)]
    cover=mask.mean()>=.25 and len(np.unique(z['group'][mask]))==2
    assert str(cover and min(checks.values())>.75)==ss['II']
    assert str(cover and good[mask].mean()>.5)==ss['III']
assert not D and not J
print('All prefixes, 200 decoder results via augmented least squares, transfers, all 32 words and II/III checked.')
print('Max null-transfer error in current gap',err)
blocks=index('blocks','arm seed world block')
totals={key:[0,0] for key in S}
for b in range(3201,3213):
    z=read(f'tape{b}');ev=read(f'events{b}')
    for name,val in tape(46,b,256).items():eq(val,z[name])
    for a in ARMS:
        data=read(a+str(b))
        for s in SEEDS:
            code=data[f'code{s}'];op=code%2;win=code//2
            live=z['noise'][:,None,:]>=np.array([.9,.1,.5])[None,:,None]
            eq(win,(op==live)|(z['coin'][:,None,:]==1))
            _,_,out=replay(a,s,np.repeat(z['p'][:,None],3,1),op,win)
            eq(out<0,op);near(out,data[f'gx{s}'][data[f'gi{s}']])
            for side,case in [('A',1-op[0,0]),('B',op[0,0]),('noise',np.full(256,2))]:
                o=op[:,case,np.arange(256)];r=win[:,case,np.arange(256)]
                weak,j,kind,delay=events(o,r)
                for k,v in zip(['weak','j','kind','delay'],[weak,j,kind,delay]):eq(v,ev[a+str(s)+side+k])
                row=blocks.pop((a,str(s),side,str(b)))
                for k,v in [('qualified',j>0),('unaided',kind==1),('prompted',kind==2),('none',(j>0)&(kind==0))]:
                    assert int(row[k])==v.sum()
                if side=='A':
                    v=totals[a,str(s)];v[0]+=(j>0).sum();v[1]+=(kind==1).sum()
assert not blocks
for key,(num,u) in totals.items():
    row=S[key]
    assert int(row['qualified'])==num and int(row['unaided'])==u
    assert str(num>=50 and u/num>.25)==row['I']
    if all(row[k]=='True' for k in ('I','II','III')):passed[key[0]].append(int(key[1]))
for a in ARMS:
    assert decisions[a]==dict(passed=passed[a],strong=len(passed[a])>=4)
print('All natural operations, 360 block rows, odds via integer likelihoods, I and decision verified.')
exact=index('exact','seed world')
for s in SEEDS:
    z=read('exact'+str(s));o=z['op'];r=z['win']
    eq(r,np.array(list(product([0,1],repeat=11))).T)
    _,_,g=replay('Rel',s,np.zeros_like(o),o,r)
    near(g,z['gap']);eq(g<0,o)
    weak,j,kind,delay=events(o,r)
    for side in 'AB':
        q=exact.pop((str(s),side));weights=np.ones(len(j),dtype='i8')
        for k in range(11):
            w=np.where((o[k]!=o[0])==(side=='A'),19,11)
            weights*=np.where(r[k],w,20-w)
        assert weights.sum()==20**11
        for key,sel in [('qualified',j>0),('unaided',kind==1),('prompted',kind==2)]:
            near(weights[sel].sum()/20**11,float(q[key]))
assert not exact
print('All 5 x 2048 Rel paths, integer masses and both stable worlds verified.')
