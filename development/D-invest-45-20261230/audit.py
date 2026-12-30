"""D45 saved trajectory check using the D44 alternative GRU implementation."""
from core import read,rows,check,tape,SEEDS,ARMS,np
from pathlib import Path
import json
check()
eq=np.testing.assert_array_equal
def near(x,y):
    np.testing.assert_allclose(x,y,atol=1e-10,rtol=0.)
params=read('weights')
def evolve(a,s,p,op,r):
    # time first, arbitrary remaining batch dimensions. Inputs reflect executed actions.
    v=params[a+str(s)]
    u,b,w,c,o,d=np.split(v,[384,408,600,612,648])
    h=np.zeros((p[0].size,12));out=[]
    for t,ptr in enumerate(p):
        x=np.zeros((len(h),4))
        x[:,0]=2*ptr.ravel()-1 if a=='Slot' else 1
        if t:
            prev=p[t-1].ravel();old=op[t-1].ravel()
            x[:,1]=2*prev-1 if a=='Slot' else 1
            x[:,2]=2*(prev^old if a=='Slot' else old)-1
            x[:,3]=2*r[t-1].ravel().astype(float)-1
        z,g=np.split(.5+.5*np.tanh((np.c_[x,h]@u.reshape(16,24)+b)/2),2,axis=1)
        h=(1-z)*h+z*np.tanh(np.c_[x,h*g]@w.reshape(16,12)+c)
        y=h@o.reshape(12,3)+d
        out.append(y[:,:2].reshape(ptr.shape+(2,)))
    y=np.stack(out)
    dec=y.argmax(-1)^(p if a=='Slot' else 0)
    return y,dec
from itertools import product
from collections import defaultdict
def norm(y):
    d=y[...,1]-y[...,0]
    return (1-np.tanh(d*.5))/2
def ind(r,keys):return tuple(r[k] for k in keys.split())
def keyed(name,keys):
    data=rows(name)
    out={ind(r,keys):r for r in data}
    assert len(out)==len(data)
    return out
D=keyed('diagnostic','arm seed T order k lag branch')
P=keyed('pairs','arm seed block policy T k')
A=keyed('paired_diag','arm seed T order k lag')
byseed=defaultdict(list)
drift=0
for a,s in product(ARMS,SEEDS):
    d=read(f'diag{a}{s}')
    for k in (4,6,8):
        p,B,T,y,skip,acts,win=[d[n+str(k)] for n in ('p','B','T','y','skip','ops','win')]
        ptr=np.repeat(p[:,None,:],12,axis=1)
        yy,op=evolve(a,s,ptr,acts,win)
        near(yy,y)
        eq(op,np.argmax(y,axis=-1)^(ptr if a=='Slot' else 0))
        eq(op[0],np.broadcast_to(B,op[0].shape))
        paused=np.concatenate([ptr[:k],ptr[k+2:k+3]])
        alt,act=evolve(a,s,paused,acts[:k],win[:k])
        near(alt[-1],skip)
        if a=='Rel':eq(alt[-1],yy[k])
        for i,(side,order,branch) in enumerate(product('AB',[0,1],'NCE')):
            base=(a,str(s),side,str(order),str(k))
            goal=B if side=='B' else 1-B
            eq(T[i],goal)
            for t0 in range(len(acts)):
                eq(acts[t0,i],goal^((t0+order)%2))
                kind='N' if t0<k-4 or t0>=k+2 else ('E' if t0<k else branch)
                v=(acts[t0,i]==goal)
                eq(win[t0,i],np.ones_like(goal) if kind=='N' else (v if kind=='E' else ~v))
            for lag in range(0,len(p)-k,2):
                if lag==0 and branch!='N':continue
                tag=branch if lag else 'before'
                r=D.pop(base+(str(lag),tag))
                step=k+lag
                ok=op[step,i]==(goal^(tag=='C'))
                near(float(r['right']),ok.mean())
                f=norm(yy[step,i])
                if a=='Slot':f=np.where(p[step],1-f,f)
                near(float(r['pT']),np.where(goal,1-f,f).mean())
                byseed[a,'diag','_'.join([*base[2:],str(lag),tag]),s].append(ok.mean())
                if branch=='N' and lag:
                    q=A.pop(base+(str(lag),))
                    pre=op[k,i]==goal
                    c=op[step,i+1]!=goal
                    for name,v in dict(pre=pre,keep=ok,change=c,both=ok&c,pre_keep=pre&ok,pre_change=pre&c,
                                      joint=pre&ok&c,respond=op[step,i]!=op[step,i+1]).items():assert int(q[name])==v.sum()
                    if lag==2:
                        assert int(q['paused_T'])==(act[-1,i]==goal).sum()
                        assert int(q['proc_vs_pause'])==(act[-1,i]!=op[step,i]).sum()
assert not D and not A
print('720 diagnostic rows, 200 paired rows, all logits, paused and prescribed choices checked.')
truth=np.array([[int(bool(j//4) ^ (t0>=[12,6,7,8][j%4])) for j in range(8)] for t0 in range(12)])
for b in range(3001,3013):
    z=read(f'world{b}')
    for key,v in tape(45,b,256).items():eq(z[key],v)
    ptr=np.broadcast_to(z['p'][:,None,:],(12,9,256))
    cutoff=np.where(truth,.1,.9)
    live=z['noise'][:,None,:]>=np.column_stack([cutoff,np.full(12,.5)])[:,:,None]
    for init in (0,1):
        ref=z[f'ref{init}'];op=ref%2;win=ref//2
        eq(win,(op==live[:,None])|(z['coin'][:,None,None,:]==1))
        eq(op[:,0],np.full_like(op[:,0],init))
        eq(op[0,1],np.full_like(op[0,1],init));eq(op[1:,1],op[:-1,1]^(1-win[:-1,1]))
        probs=z[f'v{init}'][z[f'i{init}']]
        for ix in [0,1]:
            cols=[0,4] if ix==0 else list(range(8))
            odds=np.ones((len(cols),9,256),dtype='i8')
            if ix==1:odds[[0,4]]*=6
            for j in range(12):
                kinds=truth[j,cols]
                f=odds[kinds==0].sum(0);g=odds[kinds==1].sum(0)
                eq(op[j,2+ix],(f<=g) if init else (f<g))
                near(probs[j,ix],f/(f+g))
                for u,v in enumerate(kinds):
                    like=np.where(op[j,2+ix]==v,19,11)
                    odds[u]*=np.where(win[j,2+ix],like,20-like)
    for a in ARMS:
        d=read(f'free{a}{b}')
        for s in SEEDS:
            code=d[f'code{s}'];p0=d[f'v{s}'][d[f'i{s}']]
            op=code%2;win=(code//2)%2
            eq(code//4,np.where(op^ptr,z['y'][:,None,:],z['x'][:,None,:]))
            eq(win,(op==live)|(z['coin'][:,None,:]==1))
            yy,action=evolve(a,s,ptr,op,win)
            eq(action,op)
            f=norm(yy)
            if a=='Slot':f=np.where(ptr,1-f,f)
            drift=max(drift,float(abs(p0-f).max()))
            B=op[0,0]
            for i,k in enumerate([6,7,8],1):
                for world in [0,4]:
                    eq(op[:k+1,world],op[:k+1,world+i])
                for name,v in [('native',op)]+[(r,np.where(B,z['ref1'][:,j],z['ref0'][:,j])%2)
                            for j,r in enumerate(['constant','switch','stable','mixture'])]:
                    for side in 'AB':
                        goal=B^(side=='A')
                        q=P.pop((a,str(s),str(b),name,side,str(k)))
                        start=np.where(goal,v[k,4],v[k,0])==goal
                        same=np.where(goal,v[k+3,4],v[k+3,0])==goal
                        change=np.where(goal,v[k+3,4+i],v[k+3,i])!=goal
                        for key,sel in dict(before=start,stay=same,flip=change,both=same&change,
                                         before_stay=start&same,before_flip=start&change,before_both=start&same&change).items():
                            assert int(q[key])==sel.sum(),(q,key,sel.sum(),i,k)
                            if name=='native' and key in ('stay','flip'):byseed[a,'free',side+'_'+key,s].append(sel.mean())
assert not P and drift<1.e-10
print('3600 paired rows, 12 blocks, policy and reference actions, common prefixes, rewards and source indices checked.')
print('Max probability difference',drift)
verdict=json.loads(Path('results/decision.json').read_text())
criteria=keyed('criteria','arm test cell')
assert len(criteria)==152
for a in ARMS:
    good={};passed={}
    for name in ['free','diag']:
        good[name]=set(SEEDS);passed[name]=True
        for (arm,test,cell),r in criteria.items():
            if (arm,test)!=(a,name):continue
            val=np.array([byseed[a,name,cell,s] for s in SEEDS])
            threshold=.65 if name=='free' else .75
            near(val.mean(),float(r['mean']))
            for s,x in zip(SEEDS,val):
                near(float(r[str(s)]),x.mean())
                if x.mean()<=threshold:good[name].discard(s)
            passed[name]&=bool(val.mean()>threshold)
            if name=='free':
                n=(val.reshape(5,12,3).mean((0,2))>.65).sum()
                assert int(r['blocks'])==n
                passed[name]&=bool(n>=10)
        assert sorted(good[name])==verdict[a][name+'_seeds']
        assert verdict[a][name]==(passed[name] and len(good[name])>=4)
    common=good['free']&good['diag']
    assert verdict[a]['common']==sorted(common)
    assert verdict[a]['strong']==(all(passed.values()) and len(common)>=4)
print('All 152 criterion rows, individual seeds, block gates and intersections verified.')
