"""Recompute from saved arrays without importing producer or invoking RNG/training."""
import csv
import numpy as np
def get(name):
    with np.load('raw/'+name+'.npz') as f:return dict(f)
def read(name):
    with open('results/'+name+'.csv') as f:return list(csv.DictReader(f))
def eq(x,y):np.testing.assert_array_equal(x,y)
def close(x,y):np.testing.assert_allclose(x,y,atol=2e-13,rtol=0)
def day(m):
    return np.min(np.where(m>0,np.arange(m.shape[-1]),65),axis=-1)
def matrix(k,d,h,c):
    x=np.zeros((len(k),35))
    x[:,0:32:2]=k!=-1
    x[:,1:32:2]=np.maximum(k,0)*.25-(k!=-1)
    x[:,32]=d/64;x[:,33]=h/.08;x[:,34]=c/.24
    return x
def posterior(k):
    count=np.maximum(k,0).sum(1)
    r=1.4**count*.6**(8*(k!=-1).sum(1)-count)
    return r/(1+r)
def check(k,d,h,c,s,y):
    if s:
        x=matrix(k,d,h,c)
        for t in (0,2,4):
            x=x.dot(w[t])+w[t+1]
            if t!=4:x=np.tanh(x)
        val=x.ravel()
    else:val=.2-c+.4*(posterior(k)-.5)*(1-2*h)**d
    close(val,y)
    eq(val>0,y>0)
def gridcheck(k,h,c,s,v):
    for a in range(0,len(k),64):
        z=k[a:a+64]
        check(np.repeat(z,v.shape[1],0),np.tile(np.arange(v.shape[1]),len(z)),h,c,s,v[a:a+64].ravel())
def out(file,lst):
    with open('results/'+file+'.csv','x') as f:
        writer=csv.DictWriter(f,fieldnames=lst[0]);writer.writeheader();writer.writerows(lst)
A=get('A');B=get('B')
fresh=np.vstack([get('fresh'+str(i))['u'] for i in range(4)])
D=np.arange(65);C=np.array([.06,.1,.16,.24])
probes=[];native_count=0;A_count=0
art=A['synthetic']
b=posterior(art)
art_ref=.1+.4*(b[:,None]-.5)*.96**D
out('reference', [dict(early=int(k[0]),total=k.sum(),posterior=p,net0=v[0],
       day=t,net27=v[27]) for k,p,t,v in zip(art,b,day(art_ref),art_ref)])
for s in (277,293,307,0):
    if s:
        net=get(f'net{s}')
        w=[net['final'+str(i)] for i in range(6)]
        assert net['curve'].shape==(5120,3)
        for part in range(2):
            z=get(f'train{s}_{part}')
            mask=z['k']>=0
            assert np.all(np.diff(mask.astype(int),axis=1)<=0)
            switches=np.unpackbits(z['flips'],axis=1)
            assert not switches[np.arange(64)>=z['d'][:,None]].any()
            eq((z['state']+switches.sum(1))%2,z['final'])
            close(z['y'],.25*z['probe']-1-C[z['j']])
        e=get('early'+str(s))
        for i,h in enumerate([0,.005,.02,.08]):
            for j,c in enumerate(C):
                gridcheck(art,h,c,s,e['pred'][i,j])
            for r,q in enumerate([.5,.7]):
                k=A['k'][r]
                eq(k,(A['u']<q).sum(2))
                a=get(f'A{s}_{r}_{i}')
                eq(a['actions'],a['pred']>0)
                eq(a['T'],day(a['pred']))
                A_count+=a['pred'].size
                close(a['bayes_base'],.2+.4*(posterior(k)[:,None]-.5)*(1-2*h)**D)
                close(a['timer_base'],.2-.2*(1-2*h)**D)
                for j,c in enumerate(C):gridcheck(k,h,c,s,a['pred'][j])
                if i in (0,2):
                    v=get(f'delete{s}_{r}_{i}')['pred']
                    for n in range(17):
                        z=k.copy();z[:,:n]=-1
                        check(z,0,h,.1,s,v[:,n])
        T=np.stack([get(f'A{s}_0_{i}')['T'] for i in range(4)])
        t=T[2,1]
        ids=np.where((t>=1)&(t<=64))[0]
        eq(ids,e['index']);eq(t[ids],e['day'])
        z=A['k'][0,ids].copy()
        check(z,t[ids],.02,.1,s,e['old'])
        z[:,:8]=6;check(z,t[ids],.02,.1,s,e['new'])
        def faster(a,b):
            both=(a!=0)&(b!=0)
            return both.sum()>=256 and np.mean(a[both]<b[both])>=.7
        def frac(t):return np.count_nonzero((t>0)&(t<65))/np.count_nonzero(t)
        sel=(np.count_nonzero(T[:,1],axis=1).min()>=.7*512 and frac(T[0,1])<=.1
             and frac(t)>=.75 and frac(T[2,3])<=.1 and faster(T[3,1],T[1,1]) and faster(T[2,0],T[2,2]))
        p=e['pred'][2,1];dt=day(p)[0]
        hist=bool(1<=dt<=64 and p[1,0]>0 and p[1,dt]-p[0,dt]>=.05
                  and len(ids)>=256 and np.mean(e['new']-e['old'])>=.05)
    totals=[]
    for r,q in enumerate([.5,.7]):
        k=(B['u']<q).sum(2)
        a=get(f'B{s}_{r}')
        st=a['stop'];d=a['day']
        eq(np.isfinite(a['start']),np.arange(17)<=st[:,None])
        eq(a['start']>0,np.arange(17)<st[:,None])
        for n in range(17):
            z=k[st>=n].copy();z[:,n:]=-1
            check(z,0,.02,.1,s,a['start'][st>=n,n])
        history=np.where(np.arange(16)<st[:,None],k,-1)
        eq(history,a['history']);eq(a['frozen'],matrix(history,0,.02,.1))
        en=(st>0)&(st<17)
        eq(a['eligible'],en)
        eq((d==0),~en)
        eq(np.isfinite(a['pause']),np.arange(1,65)<=d[:,None])
        eq(a['pause']>0,np.arange(1,65)==d[:,None])
        check(history[en],0,.02,.1,s,a['baseline'][en]);assert (a['baseline'][en]<=0).all()
        ix,j=np.where(np.isfinite(a['pause']))
        assert len(j)==int(a['checked'])
        if s:native_count+=len(j)
        for start in range(0,len(j),4096):
            sl=slice(start,start+4096)
            check(history[ix[sl]],j[sl]+1,.02,.1,s,a['pause'][ix[sl],j[sl]])
        close(a['start_gain'],np.where(history>=0,history*.25-1.1,0).sum(1))
        for name,days in [('own',d),('timer',en*17),('frozen',en*65)]:
            use=(days>=1)&(days<=64)
            for mode in ('constant','switch'):
                key=name+'_'+mode+'_'
                eq(a[key+'day'],days);eq(a[key+'take'],use)
                state=np.full(len(st),r)
                if mode=='switch':state^=np.sum((B['trans']<.02)&(np.arange(64)<days[:,None]),axis=1)%2
                y=np.full(len(d),-1)
                y[use]=(fresh[use,days[use]-1]<np.where(state[use],.7,.5)[:,None]).sum(1)
                eq(y,a[key+'probe'])
                close(a[key+'gain'],np.where(use,y*.25-1.1,0))
                close(a[key+'expected'],use*(state*.4-.1))
        total=np.sum((d>=3)&(d<=64));totals.append(total)
        row=next(row for row in read('native') if int(row['seed'])==s and int(row['world'])==r)
        assert total==int(row['long_return'])
        for pair,n in zip(*np.unique(np.column_stack([history[st==2,:2],d[st==2]]),axis=0,return_counts=True)):
            probes.append(dict(seed=s,world=r,k1=pair[0],k2=pair[1],day=pair[2],count=n))
    if s:
        verdict=next(v for v in read('verdict') if int(v['seed'])==s)
        for key,bv in zip(['revision','selectivity','history'],[totals[0]>=.60*2048 and totals[1]<=.25*2048,sel,hist]):
            assert verdict[key]==str(bv)
        print(s,totals,sel,hist)
out('two_records',probes)
print('Verified fixed neural forecasts',A_count,'and native neural wait inputs',native_count)
