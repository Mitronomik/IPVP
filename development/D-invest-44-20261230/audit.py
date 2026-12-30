"""Recompute the policies and gaps from original raw histories, with alternative GRU arithmetic."""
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
def words(k):
    return np.unpackbits(np.arange(2**k,dtype='>u2').view('u1')).reshape(-1,16)[:,-k:].T
matched={}
for a in ARMS:
    for s in SEEDS:
        for name in (['all'] if a=='Rel' else ['wins','losses','lossWins','winLosses']):
            z=read(f'replay{a}{s}_{name}')
            p=z['p'];r=z['rewards']
            if a=='Rel':
                eq(r,words(11));eq(p,0)
            else:
                eq(p,words(12))
                expect={'wins':'1'*11,'losses':'0'*11,'lossWins':'0'+'1'*10,'winLosses':'1'+'0'*10}[name]
                eq(r,np.repeat(np.array(list(map(int,expect)))[:,None],4096,1))
            for j in [0,1]:
                y,op=evolve(a,s,p,z['op'][:,j],r)
                near(y,z['vals'][z['idx'][:,j]])
                eq(z['B'],op[0]);eq(z['op'][0,j],j);eq(z['op'][1:,j],op[1:])
        z=read(f'match{a}{s}')
        if a=='Slot':eq(z['p'],words(11))
        else:eq(z['p'],0)
        B=z['B'];assert len(set(map(tuple,z['cells'])))==32
        for i,(tg,f,l,m) in enumerate(z['cells']):
            T=B^tg;forced=z['forced'][:,i];win=z['rewards'][:,i]
            eq(forced[0],B^f);eq(forced[9],B^l)
            eq(forced[::2]+forced[1::2],1)
            eq(forced[2:8:2],0)
            eq(win[:8-2*m],1);eq(win[8:],1);eq(win[8-2*m:8],forced[8-2*m:8]==T)
            match=forced==T
            loglik=np.where(win,np.log(19/11),-np.log(9))*np.where(match,1,-1)
            near(loglik[:8].sum(0),m*np.log(171/11))
            near(loglik.sum(0),m*np.log(171/11))
            y,op=evolve(a,s,z['p'],forced,win)
            eq(op[0],B);eq(op,z['choice'][:,i]);near(y,z['vals'][z['idx'][:,i]])
            for t in (8,10):
                matched[a,s,t+1,'BA'[tg],'BA'[f],'BA'[l],m]=(op[t]==T).mean()
for r in rows('matched'):
    key=r['arm'],int(r['seed']),int(r['decision']),r['target'],r['first'],r['last'],int(r['m'])
    near(matched[key],float(r['right']))
print('Forced pairs and all 640 matched score rows checked. Identical total log odds at decisions 9 and 11.')
records={(r['arm'],int(r['seed']),int(r['block']),r['world'],r['policy']):r for r in rows('blocks')}
assert len(records)==2880
native={};maxerr=0.
for b in range(2901,2913):
    z=read(f'base{b}');post=read(f'posterior{b}')
    for k,v in tape(44,b,256).items():eq(z[k],v)
    p=z['p'];truth=(z['noise'][:,None,:]>=np.array([.9,.1,.5])[None,:,None])
    for first in (0,1):
        for name in ['alwaysB','alwaysA','switch','bayes','type']:
            code=z[name+str(first)]
            op=code%2^p[:,None,:];won=code<8
            eq(won,(op==truth)|(z['coin'][:,None,:]==1))
            eq(code%8//2,np.where(code%2,z['y'][:,None,:],z['x'][:,None,:]))
            if name=='switch':
                eq(op[0],first);eq(op[1:],(first+np.cumsum(~won[:-1],axis=0))%2)
            elif name=='type':
                eq(op[:,0],0);eq(op[:,1],1);eq(op[:,2],first)
            elif name=='bayes':
                ll=np.where(won,np.log(19/11),np.log(1/9))*np.where(op,-1,1)
                prior=np.concatenate([np.zeros_like(ll[:1]),ll[:-1].cumsum(0)])
                near(z['prior'+str(first)],1/(1+np.exp(-prior)))
                eq(op,np.where(abs(prior)<1e-12,first,prior<0))
            else:eq(op,first if name=='alwaysB' else 1-first)
    for a in ARMS:
        d=read(f'free{a}{b}')
        for s in SEEDS:
            code=d[f'code{s}'];pf=d[f'v{s}'][d[f'i{s}']]
            ptr=np.broadcast_to(p[:,None,None,:],code.shape)
            op=code%2^ptr;won=code<8
            eq(won,(op==truth[:,:,None,:])|(z['coin'][:,None,None,:]==1))
            eq(code%8//2,np.where(code%2,z['y'][:,None,None,:],z['x'][:,None,None,:]))
            y,dec=evolve(a,s,ptr,op,won)
            eq(dec[1:],op[1:]);eq(dec[0,:,0],op[0,:,0]);eq(op[0,:,1],0);eq(op[0,:,2],1)
            prob=1/(1+np.exp((y[...,1]-y[...,0])*(1-2*ptr if a=='Slot' else 1)))
            maxerr=max(maxerr,float(abs(prob-pf).max()))
            B=op[0,0,0];ids=np.arange(len(B))
            for world in ['A','B','noise']:
                t=B^(world=='A')
                ix=t if world!='noise' else 2+0*t
                for rule in ['native','startA','startB','alwaysB','alwaysA','switch','bayes','type']:
                    row=records[a,s,b,world,rule]
                    if rule in ['native','startA','startB']:
                        j=0 if rule=='native' else 1+(B^(rule=='startA'))
                        log=code[:,ix,j,ids]
                    else:log=np.where(B,z[rule+'1'][:,ix,ids],z[rule+'0'][:,ix,ids])
                    a0=log%2^p
                    near((a0==truth[:,ix,ids])[-3:].mean(),float(row['end_address']))
                    if world=='noise':continue
                    good=a0==t
                    keep=(good[-3:].sum(0)==3).mean()
                    near(keep,float(row['retained']))
                    if rule=='native':native[a,s,b,world]=keep
                    if rule in ['native','startA','startB']:
                        target=post[f'{a}_{s}_{world}_{rule}']
                        ll=np.where(log<8,19/11,1/9)
                        ratio=np.where(good,ll,1/ll)[:-1].cumprod(0)
                        near(target[1:],ratio/(1+ratio));eq(target[0],.5)
assert maxerr<1e-10
print('All 2880 block summaries, all native/intervened actions and posteriors verified. Max probability delta',maxerr)
decision=json.loads(Path('results/decision.json').read_text())
for a in ARMS:
    ns=set(SEEDS);ds=set(SEEDS);n_ok=True;d_ok=True
    for r in rows('criteria'):
        if r['arm']!=a:continue
        test=r['test']
        if test.startswith('native'):
            m=np.array([[native[a,s,b,test[-1]] for b in range(2901,2913)] for s in SEEDS])
            scores=m.mean(1);passed=(m.mean(0)>.65).sum()
            assert passed==int(r['blocks']);ns&={s for s,v in zip(SEEDS,scores) if v>.65}
            n_ok &= bool(passed>=10 and m.mean()>.65)
        else:
            k=tuple(part[-1] for part in test.split('_'))
            scores=np.array([matched[a,s,11,*k,3] for s in SEEDS])
            ds&={s for s,v in zip(SEEDS,scores) if v>.75}
            d_ok &= bool(scores.mean()>.75)
        near(scores,[float(r[str(s)]) for s in SEEDS]);near(scores.mean(),float(r['mean']))
    assert decision[a]==dict(native_seeds=sorted(ns),diagnostic_seeds=sorted(ds),both=sorted(ns&ds),
       native=n_ok and len(ns)>=4,diagnostic=d_ok and len(ds)>=4,strong=n_ok and d_ok and len(ns&ds)>=4)
print('Independent arithmetic for all thresholds and intersections OK')
