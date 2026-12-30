"""Reconstruct all held-out decisions with alternative GRU algebra and posterior calculation."""
from core import *
import json
from collections import defaultdict
check()
eq=np.testing.assert_array_equal
def unique(table,**k):
    hit,=[x for x in table if all(x[n]==str(v) for n,v in k.items())]
    return hit
def confirm(row,**vals):
    for k,v in vals.items():
        if isinstance(v,(bool,np.bool_)):assert row[k]==str(v),(row,k,v)
        else:assert abs(float(row[k])-v)<1e-12,(row,k,v)
def replay(arm,s,c,kind):
    # steps x policies x worlds x concatenated episodes
    if kind!='free':c=c[:,None,:,:]
    n,m=c.shape[1:3]
    assert c.shape==(12,n,m,3072)
    U,b,V,d,A,e=restore(read('weights')[arm+str(s)])
    *_,D,jj=restore(read(f'fit{arm}{s}')['new'])
    gatew=read(f'router{arm}{s}')['path'][-1]
    h=np.zeros((n,m,3072,12));last=np.zeros((n,m,3072,3))
    log_odds=np.zeros((n,m,3072))
    seq=[]
    for t,bits in enumerate(c):
        ptr=Z['p'][t];current=np.broadcast_to(2*ptr-1 if arm=='Slot' else 1,(n,m,3072))
        x=np.concatenate([current[...,None],last],axis=-1)
        pre=x@U[:4]+h@U[4:]+b
        z,r=np.split(.5*(1+np.tanh(.5*pre)),2,axis=-1)
        h=(1-z)*h+z*np.tanh(x@V[:4]+(h*r)@V[4:]+d)
        o=(h@A+e)[...,:2].argmax(-1)
        l=(h@D+jj)[...,:2].argmax(-1)
        X=np.concatenate([h,x,(2*o-1)[...,None],(2*l-1)[...,None]],axis=-1)
        if arm=='Slot':o=o^ptr;l=l^ptr
        eq(o,bits&1);eq(l,bits>>1&1)
        def select(k):
            v=gatew[k]
            inp=X[k+2] if kind=='free' else X
            return (np.tanh(inp@v[:288].reshape(18,16)+v[288:304])@v[-17:-1]+v[-1])>0
        if kind=='free':
            sel=bits>>2&1
            eq(sel[0],0);eq(sel[1],1);eq(sel[2],select(0));eq(sel[3],select(1))
            eq(sel[4],np.tile(random[t],(m,1)))
            eq(sel[5],sw if t else 0)
            eq(sel[6],(l[6]!=o[6])&(l[6]==desired) if t else 0)
            eq(sel[7],(l[7]!=o[7])&(abs(log_odds[7])>1e-9)&(l[7]==(log_odds[7]<0)))
            act=np.where(sel,l,o)
            win=bits>>3
            sw=sel[5]^(1-win[5]);desired=act[6]^(1-win[6])
        else:
            eq(bits>>2&1,select(0));eq(bits>>3&1,select(1))
            act=bits>>4&1;win=bits>>5
            eq(act,np.tile(forced[t],(1,m,1)) if kind=='forced' else o)
        live=Y[t,:m]^ptr
        addr=act^ptr
        first,second=Z['x'][t],Z['y'][t]
        right=np.where(live,second,first)==np.where(addr,second,first)
        eq(win,right|(Z['coin'][t]==1))
        seq.append((act,win,right,log_odds))
        log_odds=log_odds+(1-2*act)*np.where(win,np.log(19/11),-np.log(9))
        last=np.stack([current,2*(addr if arm=='Slot' else act)-1,2*win-1],axis=-1)
    return [np.stack(r) for r in zip(*seq)]
def loadblocks(x):
    return np.concatenate(list(x),axis=-1)
stored=[read('tapes'+str(i)) for i in [0,3,6,9]]
Z={k:np.concatenate([x[k][i] for x in stored for i in range(3)],axis=-1) for k in stored[0]}
for k in Z:
    eq(Z[k],np.concatenate([tape(480,b,256)[k] for b in range(4001,4013)],axis=-1))
random=np.hstack([rng(483,b).random((12,256))<.5 for b in range(4001,4013)])
forced=np.hstack([rng(484,b).integers(2,size=(12,256),dtype='i1') for b in range(4001,4013)])
Y=np.stack([Z['noise']>=v for v in (.9,.1,.5,np.r_[np.full(6,.9),np.full(6,.1)][:,None],np.r_[np.full(6,.1),np.full(6,.9)][:,None])],1)
A,B,T,R,S=[rows(n) for n in ('criteria','blocks','games','returns','summary')]
dec=json.loads(Path('results/decision.json').read_text())
for arm in ARMS:
    store=defaultdict(list);passed=[]
    for s in SEEDS:
        z=read(f'exam{arm}{s}')
        cf,ci,cn=[loadblocks(z[k]) for k in ('game','forced','native')]
        ops,win,right,_=replay(arm,s,cf,'free')
        _,_,_,odds=replay(arm,s,ci,'forced')
        act,success,_,old=replay(arm,s,cn,'native')
        eq(cn%4,cf[:,0,:2]%4)
        l=ci>>1&1
        mask=((ci&1)!=l)&(abs(odds[:,0])>=np.log(4)-1e-10)
        need=l==(odds[:,0]<0)
        data={}
        for k in [0,1]:
            m=mask&(need==k)
            data['n'+'OH'[k]]=m.sum()
            data['choose'+'OH'[k]]=((ci>>2&1)[m]==k).mean()
            data['ctrl'+str(k)]=((ci>>3&1)[m]==k).mean()
        b=(data['chooseH']+data['chooseO'])/2
        y=(data.pop('ctrl0')+data.pop('ctrl1'))/2
        I=min(data['nH'],data['nO'])>=100 and min(data['chooseH'],data['chooseO'])>.65 and b-y>.05
        acc=right[:,:,:2].mean((0,2,3))
        gain=acc[2]-max(acc[[0,1,3,4,5,6]])
        gap=right[:,2,:2].mean((0,2))-right[:,:2,:2].mean((0,3)).max(0)
        II=gain>.01;III=min(gap)>=-.02
        if I and II and III:passed.append(s)
        ids=dict(arm=arm,seed=s)
        confirm(unique(A,**ids),**data,balanced=b,control=y,gain=gain,deltaF=gap[0],deltaI=gap[1],I=I,II=II,III=III,passed=I and II and III)
        for k,p in enumerate('OHGYRSWP'):
            for j,w in enumerate(['F','I','noise','FI','IF']):
                item=unique(T,**ids,world=w,policy=p)
                hit=right[:,k,j];reward=win[:,k,j]*2-1
                code=cf[:,k,j];conf=(code&1)!=(code>>1&1)
                sel=code>>2&1
                both=((conf&(sel==1)).any(0)&(conf&(sel==0)).any(0)).mean()
                confirm(item,address=hit.mean(),reward=reward.mean(),disagree=conf.mean(),late=hit[6:].mean(),both_visited=both)
                if j<2:store[p].append([hit.mean(),reward.mean(),conf.mean(),both])
                sub=[r for r in B if r['arm']==arm and r['seed']==str(s) and r['policy']==p and r['world']==w]
                eq([int(r['hit']) for r in sub],hit.reshape(12,12,256).sum((0,2)))
        pref=act[0,0]
        for event in ('protect','revert'):
            seen=np.zeros_like(pref,bool)
            sums=defaultdict(int)
            for t in range(2,9):
                oddsB=(1-2*pref)*old[t,0]
                fresh=(act[t,0]==pref)&~seen
                if event=='revert':
                    fresh&=(act[t-1,0]!=pref)&(success[t-1,0]>0)&(oddsB<=-np.log(9)+1e-10)
                else:fresh&=(success[t,0]>0)&(oddsB>=np.log(9)-1e-10)
                seen|=fresh
                nxt=cn[t+1];o=nxt&1;l=nxt>>1&1
                for side in 'AB':
                    use=fresh&(success[t,0]>0)&((pref==np.arange(2)[:,None])==(side=='B'))
                    sums[side]+=use.sum()
                    for name,v in zip('OHGY',[o,l,np.where(nxt&4,l,o),np.where(nxt&8,l,o)]):
                        sums[side+name]+=((v!=pref)&use).sum()
            for side,p in itertools.product('AB','OHGY'):
                confirm(unique(R,**ids,policy=p,world=side,event=event),n=sums[side],chooseA=sums[side+p])
        print(arm,s,'decisions, outcomes, block hits, returns and criteria verified',flush=True)
    for p,r in store.items():
        a,b,c,d=np.mean(r,axis=0)
        confirm(unique(S,arm=arm,policy=p),stable=a,reward=b,disagree=c,both=d)
    assert dec[arm]==dict(passed=passed,strong=len(passed)>=4)
print('Verified all final decisions and stable summaries')
