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
def replay(arm,s,c,kind,aux,keys=None):
    # steps x policies x worlds x concatenated episodes
    if kind!='free':c=c[:,None,:,:]
    n,m=c.shape[1:3]
    assert c.shape==(12,n,m,3072)
    U,b,V,d,A,e=restore(read('weights')[arm+str(s)])
    *_,D,jj=restore(read(f'fit{arm}{s}')['new'])
    gatew=dict(zip('GYXZ',np.vstack([read(f'{mode}{arm}{s}')['path'][-1] for mode in ('router','mix')])))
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

        def select(name,u,swap):
            v=gatew[name]
            y=u.copy()
            y[...,16]=np.where(swap,u[...,17],u[...,16])
            y[...,17]=np.where(swap,u[...,16],u[...,17])
            second=(np.tanh(y@v[:288].reshape(18,16)+v[288:304])@v[-17:-1]+v[-1])>0
            return np.logical_xor(second,swap)
        if kind=='free':
            sel=bits>>2&1
            eq(sel[0],0);eq(sel[1],1)
            for k,pol in enumerate(names[2:10],2):
                swap=Z['shift'][t] if pol[-1]=='r' else int(pol[-1])
                eq(sel[k],select(pol[0],X[k],swap))
            eq(aux[t],select('X',X[7],1-Z['shift'][t]))
            eq(sel[10],np.tile(Z['random'][t],(m,1)))
            eq(sel[11],sw if t else 0)
            eq(sel[12],(l[12]!=o[12])&(l[12]==desired) if t else 0)
            eq(sel[13],(l[13]!=o[13])&(abs(log_odds[13])>1e-9)&(l[13]==(log_odds[13]<0)))
            act=np.where(sel,l,o);win=bits>>3
            sw=sel[11]^(1-win[11]);desired=act[12]^(1-win[12])
        else:
            for k,name in enumerate('GYXZ'):
                for swap in [0,1]:
                    eq((aux[t]>>(2*k+swap))&1,select(name,X[0],swap))
            eq(keys[t],sum((X[0,...,k+12]+1)*3**k for k in range(6)))
            act=bits>>2&1;win=bits>>3
            eq(act,np.tile(Z['forced'][t],(1,m,1)) if kind=='forced' else o)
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
stored=[read('held'+str(i)) for i in [0,3,6,9]]
Z={k:np.concatenate([x[k][i] for x in stored for i in range(3)],axis=-1) for k in stored[0]}

for b in range(5001,5013):
    data=tape(490,b,256)
    data['shift']=rng(491,b).integers(2,size=(12,256),dtype='i1')
    data['forced']=rng(492,b).integers(2,size=(12,256),dtype='i1')
    data['random']=rng(493,b).random((12,256))<.5
    for key in Z:eq(data[key],stored[(b-5001)//3][key][(b-5001)%3])
names='O H G0 G1 Gr X0 X1 Xr Yr Zr R S W P'.split()
Y=np.stack([Z['noise']>=v for v in (.9,.1,.5,np.r_[np.full(6,.9),np.full(6,.1)][:,None],np.r_[np.full(6,.1),np.full(6,.9)][:,None])],1)
A,B,T,R,S=[rows(n) for n in ('criteria','blocks','games','returns','paired')]
dec=json.loads(Path('results/decision.json').read_text())
for arm in ARMS:
    store=defaultdict(list);passed=[]
    for s in SEEDS:
        z=read(f'exam{arm}{s}')
        ids=dict(arm=arm,seed=s)
        cf,ci,cn,bi,bn=[loadblocks(z[k]) for k in ('game','rec','old','bits','oldbits')]
        _,win,right,_=replay(arm,s,cf,'free',loadblocks(z['shadow']))
        _,_,_,odds=replay(arm,s,ci,'forced',bi,loadblocks(z['keys']))
        act,success,_,old=replay(arm,s,cn,'native',bn,loadblocks(z['oldkeys']))
        eq(cn%4,cf[:,0,:2]%4)
        l=ci>>1&1;dis=(ci&1)!=l
        mask=dis&(abs(odds[:,0])>=np.log(4)-1e-10)
        need=l==(odds[:,0]<0)
        data={}
        for k,r in enumerate('GYXZ'):
            votes=(bi>>(k*2))&3
            flips=((votes==1)|(votes==2))[dis].mean()
            left=mask&~need;rightH=mask&need
            o=(votes[left]==0).mean();h=(votes[rightH]==3).mean()
            data[r]=(flips,o,h,(o+h)/2)
            confirm(unique(S,**ids,router=r),flip=flips,nO=left.sum(),nH=rightH.sum(),O_both=o,H_both=h)
        I=data['X'][0]<=.05 and data['G'][0]-data['X'][0]>.05
        II=min(left.sum(),rightH.sum())>=100 and min(data['X'][1:3])>.65 and data['X'][3]-data['Z'][3]>.05
        acc=right[:,:,:2].mean((0,2,3))
        gain=acc[7]-max(acc[[0,1,2,4,9,10,11,12]])
        gap=right[:,7,:2].mean((0,2))-right[:,:2,:2].mean((0,3)).max(0)
        III=gain>.01 and min(gap)>=-.02
        if I and II and III:passed.append(s)
        confirm(unique(A,**ids),gain=gain,deltaF=gap[0],deltaI=gap[1],I=I,II=II,III=III,passed=I and II and III)
        for k,p in enumerate(names):
            for j,w in enumerate(['F','I','noise','FI','IF']):
                item=unique(T,**ids,world=w,policy=p)
                hit=right[:,k,j];reward=win[:,k,j]*2-1
                code=cf[:,k,j];conf=(code&1)!=(code>>1&1)
                sel=code>>2&1
                both=((conf&(sel==1)).any(0)&(conf&(sel==0)).any(0)).mean()
                confirm(item,address=hit.mean(),reward=reward.mean(),disagree=conf.sum(),late=hit[6:].mean(),both=both,H=sel[conf].sum())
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
                choices=dict(O=o,H=l)
                for key in ('G0','Gr','X0','X1','Xr','Zr'):
                    k='GYXZ'.index(key[0])
                    swap=Z['shift'][t+1] if key[1]=='r' else int(key[1])
                    choices[key]=np.where((bn[t+1]>>(2*k+swap))&1,l,o)
                for side in 'AB':
                    use=fresh&(success[t,0]>0)&((pref==np.arange(2)[:,None])==(side=='B'))
                    sums[side]+=use.sum()
                    for name,v in choices.items():
                        sums[side+name]+=((v!=pref)&use).sum()
            for side,p in itertools.product('AB',choices):
                confirm(unique(R,**ids,policy=p,world=side,event=event),n=sums[side],chooseA=sums[side+p])
        print(arm,s,'all decisions, both orders, keys, block hits, returns and criteria verified',flush=True)
    assert dec[arm]==dict(passed=passed,strong=len(passed)>=4)
print('Verified all final decisions')
