"""Recompute all test choices and the main scores in float64 without model imports."""
from pathlib import Path
import numpy as np
import csv,zipfile,io
def read(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def cell(m,h,r):
    x=np.eye(4)[r%4]*np.where(r>3,1.,-1.)[:,None]
    q=np.concatenate([x,h],1)@m['W']+m['b']
    z,g=np.split(1/(1+np.exp(-q)),2,axis=1)
    t=np.tanh(np.concatenate((x,h*g),1)@m['U']+m['u'])
    return z*h+(1-z)*t
def prob(m,h):return 1/(1+np.exp(-(h@m['P']+m['p'])))
def choose(s,order):
    i=np.arange(len(s))
    ix=np.argsort(order,axis=1)
    values=np.take_along_axis(s,ix,axis=1)
    if np.any(values.max(1)<=0):
        best=values.argmax(1);return np.where(values[i,best]<=0,0,ix[i,best]+1)
    return ix[i,values.argmax(1)]+1
def value(n,s):return (np.tanh(s@n['A']+n['a'])@n['B']+n['b'])[...,0]

def check(index,main,panels):
    seed=7100000+101*index
    with zipfile.ZipFile(f'artifacts/train_{seed}.zip') as z:
        def weights(prefix,names):return {k:read(z,prefix+'/'+k).astype(float) for k in names}
        m=weights('mem/1200','WbUuPp')
        head=weights('head/1000','AaBb');init=weights('head/0','AaBb')
    with zipfile.ZipFile(f'artifacts/life_{seed}.zip') as z:
        r=lambda k:read(z,k)
        w=r('env/tape');order=r('env/rank')
        n,d,T=w.shape;ii=np.arange(n)
        assert not r('external_reward').any()
        ab=r('env/ab');stable=~r('env/noise')
        query=(r('env/angles')+2)%4
        target=np.where(query>1,1-ab,ab)
        def accuracy(mem):
            p=np.take_along_axis(prob(m,mem),query,axis=2)
            return np.where(p==.5,.5,(p>.5)==target)[stable].mean()
        maxerr=0.;gaps=[];checked=0;flips=0
        for method in ('active','initial','random','balanced','uncertain','short','matched','matched_initial'):
            h=np.zeros((n,d,16));recent=h.copy();cnt=np.zeros((n,d),int)
            log=r(method+'/log')
            for j in range(T):
                if method=='uncertain':
                    p=prob(m,h);s=.25-((p-.5)**2).mean(2)
                elif method=='balanced':s=17-cnt
                elif method in ['random','matched','matched_initial']:s=np.ones_like(cnt)
                else:s=value(init if method=='initial' else head,h)
                a=choose(s,order[j])
                if method.startswith('matched'):
                    origin='active' if method=='matched' else 'initial'
                    a=np.where(r(origin+'/counts').sum(1)<=j,0,a)
                # Compare the selected address with the independent score. Float32 ties
                # only count as agreement within the recorded tolerance; replay actual input.
                original=log[j,:,0].astype(int)
                if np.any(a!=original):
                    flips+=(a!=original).sum()
                    full=np.column_stack([np.zeros(n),s])
                    gap=full[ii,a]-full[ii,original]
                    gaps.append(np.max(np.abs(gap)))
                    assert gaps[-1]<1e-5,(index,method,j,gaps[-1])
                k=ii[original>0];u=original[k]-1
                obs=w[k,u,cnt[k,u]]
                assert np.array_equal(obs,log[j,k,1]) and (log[j,original==0,1]==255).all()
                recent[k,u]=cell(m,np.zeros((len(k),16)),obs)
                h[k,u]=recent[k,u] if method=='short' else cell(m,h[k,u],obs)
                cnt[k,u]+=1
                checked+=n
                if method=='active':
                    maxerr=max(maxerr,np.abs(h[k,u]-r('active/writes')[j,k]).max(initial=0))
            states={method:h}
            if method=='active':
                states.update(last=recent,reset=h*0,other=np.roll(h,1,axis=0),yoked=h)
                maxerr=max(maxerr,np.max(np.abs(prob(m,h)-r('predicted'))))
            for k,v in states.items():
                err=abs(accuracy(v)-float(main[index,k]['accuracy']))
                assert err<1e-5,(index,k,err)
            assert np.array_equal(cnt,r(method+'/counts'))
            maxerr=max(maxerr,np.max(np.abs(h-r(method+'/final'))))
        tape=r('panel/tape')
        b=len(tape[0]);i=np.arange(b);start=np.zeros((b*4,16))
        for frame in tape:start=cell(m,start,frame.flatten())
        state=start.reshape(b,4,16);addr=r('panel/address')
        u,a=addr[:,0],addr[:,1]
        swap=state.copy();swap[i,u]=state[i,a];swap[i,a]=state[i,u]
        fresh=state.copy();fresh[i,u]=cell(m,state[i,u],r('panel/fresh'))
        repeat=state.copy();repeat[i,u]=cell(m,state[i,u],tape[-1,i,u])
        for method,nn in [('active',head),('initial_head',init)]:
            for tag,hh in [('base',state),('swap',swap),('fresh',fresh),('repeat',repeat)]:
                s=value(nn,hh)
                action=choose(s,r('panel/rank'))
                old=r('panel/'+method+'/'+tag)
                if not np.array_equal(action,old):
                    flips+=(action!=old).sum()
                    q=np.column_stack([np.zeros(b),s])
                    gaps.append(np.max(abs(q[i,old]-q[i,action])))
                    assert gaps[-1]<1e-5
                tested=(old==1+(a if tag=='swap' else u)).mean()
                var={'base':'new','swap':'moved'}.get(tag,tag)
                assert abs(tested-float(panels[index,method][var]))<1e-10
                checked+=b
        assert maxerr<1e-5,(index,maxerr)
        print(index,'choices',checked,'state_or_probability_error',maxerr,'different_argmax',flips,'max_gap',max(gaps,default=0))
if __name__=='__main__':
    def get(f):
        with open('results/'+f+'.csv') as src:return {(int(q['index']),q['method']):q for q in csv.DictReader(src)}
    main,panels=get('individual'),get('panel')
    for i in range(16):check(i,main,panels)
