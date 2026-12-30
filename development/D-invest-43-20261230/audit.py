"""Recompute train outcomes, native and clamped actions, reference posteriors, and contrast counts."""
from core import read,rows,tape,SEEDS,ARMS,np,check
import json
from pathlib import Path
eq=np.testing.assert_array_equal
def near(x,y):
    np.testing.assert_allclose(x,y,atol=1.e-10,rtol=0.)
check()
modes=['Prior75','Prior50']
net={};traces={};reg=read('regimes')
for mode in modes:
    for s in SEEDS:
        for a in ARMS:
            f=read(f'{mode}fit{a}{s}')
            assert f['path'].shape==(25,651) and f['selected'].shape==(480,12,128)
            assert np.isfinite(f['stats']).all() and np.isfinite(f['path']).all()
            traces[mode,s,a]=f
            eq(f['path'][0],traces['Prior75',s,'Slot']['path'][0])
            A,b,B,c,C,d=np.split(f['path'][-1],[384,408,600,612,648])
            net[mode,s,a]=A.reshape(16,24),b,B.reshape(16,12),c,C.reshape(12,3),d
for j in range(480):
    z=tape(3,j+1,128)
    for m,pr in zip(modes,[.75,.5]):
        high=z['regime']<pr
        eq(reg[m][j,0],high)
        eq(reg[m][j].sum(1),high.sum())
        r=np.random.default_rng([2026123042,1,j+1])
        for t in range(1,12):
            eq(reg[m][j,t],reg[m][j,t-1][r.permutation(128)] if t%3==0 else reg[m][j,t-1])
    for key,f in traces.items():
        prob=.1+.8*reg[key[0]][j]
        code=f['selected'][j];act=code%2
        hit=(act==z['p'])==(z['noise']<prob)
        eq(code,act+2*np.where(act,z['y'],z['x'])+8*(~hit&(z['coin']==0)))
        eq(f['stats'][j,-2:],[2*(code<8).mean()-1,hit.mean()])
print('14745600 training outcomes OK, verified both priors and identical permutations')
def gru(w,x,h):
    u,b,v,c,o,d=w
    z,r=np.split(.5+.5*np.tanh((np.c_[x,h]@u+b)/2),2,axis=1)
    h=(1-z)*h+z*np.tanh(np.c_[x,h*r]@v+c)
    return h,(h@o+d)[:,:2]
tree=read('tree')
rew=tree['reward']
eq(rew,(np.arange(2048)[:,None]>>np.arange(10,-1,-1))&1)
for (mode,s,a),w in net.items():
    if a!='Rel':continue
    h=np.zeros((2048,12));x=np.zeros((2048,4));x[:,0]=1
    for t in range(12):
        h,y=gru(w,x,h);old=tree[mode+str(s)][:,t]
        near(y,old);eq(y.argmax(1),old.argmax(1))
        if t<11:x[:,1:]=np.c_[np.ones(2048),2*y.argmax(1)-1,2*rew[:,t]-1]
print('20480 complete reward strings, actions and logits OK')
forks={(r['mode'],r['arm'],int(r['seed']),int(r['block']),r['change'],int(r['k'])):r for r in rows('forks')}
profiles={(r['mode'],r['arm'],int(r['seed']),int(r['block']),r['case']):r for r in rows('profiles')}
assert len(forks)==26*8*12 and len(profiles)==28*13*12
names=['H','L','noise']+[d+str(t) for d in ['HL','LH'] for t in [4,5,7,8]]+['HLH','LHL']
rates=[]
for n in names:
    if n=='noise':rates.append([.5]*12);continue
    seq=n*12 if len(n)==1 else n[0]*int(n[-1])+n[1]*(12-int(n[-1])) if n[-1].isdigit() else ''.join(c*4 for c in n)
    rates.append([.9 if c=='H' else .1 for c in seq])
rate=np.array(rates).T[:,:,None]
def validate(code,mode,a,s):
    slot=code%2;f=slot==p;hit=slot==live
    eq(code,slot+2*np.where(slot,z['y'][:,None,:],z['x'][:,None,:])+8*(~hit&(z['coin'][:,None,:]==0)))
    for i,n in enumerate(names):
        r=profiles[mode,a,s,b,n]
        near([float(r[k]) for k in ['address','follow','success','all_steps']],
             [hit[10:,i].mean(),f[10:,i].mean(),(code[10:,i]<8).mean(),hit[:,i].mean()])
        if n in ('HLH','LHL'):
            near(float(r['triplet']),np.logical_and.reduce([f[t,i]==(rate[t,i,0]>.5) for t in (3,7,11)]).mean())
        if not n[-1].isdigit() or a in ['type','oracle']:continue
        k=int(n[-1]);base=int(n[0]=='L');eq(f[:k+1,i],f[:k+1,base])
        eligible=np.flatnonzero(f[k,i]!=(n[0]=='L'))
        changed=f[-1,i,eligible]==base;still=f[-1,base,eligible]==base
        row=forks[mode,a,s,b,n[:2],k]
        eq([int(row[v]) for v in ['risk','revised','false','only_changed','only_stable','both','any_false']],
           [len(eligible),changed.sum(),still.sum(),(changed&~still).sum(),(still&~changed).sum(),(still&changed).sum(),
            (f[k+1:,base,eligible]==base).any(0).sum()])
err=0.
for b in range(2801,2813):
    z=read(f'base{b}')
    for k,v in tape(43,b,256).items():eq(z[k],v)
    p=z['p'][:,None,:];live=np.where(z['noise'][:,None,:]<rate,p,1-p)
    for a in ['follow','invert','fixed','switch','stable','hazard','type','oracle']:
        code=z[a];act=code%2
        validate(code,'Ref',a,0)
        if a in ('stable','hazard'):
            post=np.full(act.shape[1:],.5)
            for t in range(12):
                near(z[a+'_prior'][t],post)
                inv=act[t]!=p[t];eq(inv,post<.5-1e-12)
                ll=np.where(inv,.55,.95)
                h=post*np.where(code[t]<8,ll,1-ll)
                l=(1-post)*np.where(code[t]<8,1.5-ll,ll-.5)
                post=h/(h+l)
                if a=='hazard':post=.75*post+.125
        elif a=='switch':
            eq((act!=p)[0],False)
            eq((act!=p)[1:],np.cumsum(code[:-1]>=8,axis=0)%2)
        else:
            eq(act,dict(follow=p+0*act,invert=1-p+0*act,fixed=0*act,oracle=live,type=np.where(rate>=.5,p,1-p))[a])
    for mode in modes:
        for a in ARMS:
            d=read(f'{mode}{a}{b}')
            for s in SEEDS:
                code=d[f'code{s}'];validate(code[:,:13],mode,a,s)
                pf=d[f'v{s}'][d[f'i{s}']]
                alt=live[:,3:11]
                slot=code[:,13:]%2
                eq(code[:,13:],slot+2*np.where(slot,z['y'][:,None,:],z['x'][:,None,:])+8*((slot!=alt)&(z['coin'][:,None,:]==0)))
                eq(slot,code[:,[0]*4+[1]*4]%2)
                h=np.zeros((21*256,12))
                for t in range(12):
                    x=np.zeros((len(h),4));curr=np.tile(z['p'][t],21)
                    x[:,0]=1 if a=='Rel' else 2*curr-1
                    if t:
                        prev=np.tile(z['p'][t-1],21)
                        old=code[t-1].ravel()%2
                        x[:,1]=1 if a=='Rel' else 2*prev-1
                        x[:,2]=2*(old!=prev)-1 if a=='Rel' else 2*old-1
                        x[:,3]=np.where(code[t-1,list(range(13))+[0]*4+[1]*4].ravel()<8,1,-1)
                    h,y=gru(net[mode,s,a],x,h)
                    eq(code[t].ravel()%2,y.argmax(1) if a=='Slot' else y.argmax(1)^curr)
                    prob=1/(1+np.exp((y[:,1]-y[:,0])*(1-2*curr if a=='Slot' else 1)))
                    err=max(err,abs(prob-pf[t].ravel()).max())
assert err<1e-10
print(len(profiles),'profiles and',len(forks),'paired forks verified, max probability delta',err)
result=json.loads(Path('results/decision.json').read_text())
for a in ARMS:
    eligible=set(SEEDS);ok=True
    for r in rows('criteria'):
        if r['arm']!=a:continue
        lim=float(r['threshold'])
        def okval(x):
            if x=='':return False
            v=float(x)
            return v<lim if r['op']=='<' else v>lim if r['op']=='>' else v>=lim
        passing={s for s in SEEDS if okval(r[str(s)])}
        assert len(passing)==int(r['seeds'])
        eligible &= passing
        ok &= okval(r['pooled']) and int(r['blocks'])>=10
    assert result[a]==dict(intersection=sorted(eligible),pooled_and_blocks=ok,satisfied=ok and len(eligible)>=4)
print('Threshold intersections verified')
