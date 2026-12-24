"""Recompute the policies, utilities and pass conditions without importing project code."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import io,zipfile,csv
def read(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def readall(path):
    with zipfile.ZipFile(path) as z:return {k[:-4]:read(z,k[:-4]) for k in z.namelist() if k.endswith('.npy')}
def weights(z,prefix,dtype='float32'):
    return {k:z[prefix+k].astype(dtype) for k in ['W','U','V','b','u','v']}
def step(w,x,h):
    z,r=np.split(expit(np.hstack((x,h))@w['W']+w['b']),2,axis=1)
    c=np.tanh(np.hstack((x,r*h))@w['U']+w['u'])
    return c+(h-c)*z
def private(v,d):
    code=d['input/code'].astype(int)
    x=np.ones((len(code),2),'float32')
    h=np.zeros((len(code),12),'float32')
    for b in range(6):
        x[:,0]=np.where(code&(1<<b),1,-1)*(1 if b==0 else .5)
        x[:,1]=int(b==0)
        h=step(v,x,h)
        if b==0:h+=d['input/eta']
    x[:,0]=-.3;x[:,1]=-1
    val=(step(v,x,h)@v['V']+v['v'])[:,:2]
    assert np.array_equal(val,d['input/raw'])
    assert np.array_equal(val.argmax(1),d['input/private'])
    assert np.array_equal(val.max(1),d['input/score'])
def network(w,c,table,reset=False):
    dt=w['W'].dtype
    length,n=c.shape
    x=np.zeros((n,5),dt);h=np.zeros((n,12),dt)
    action=np.empty((length,n),int)
    for j in range(length):
        if reset:h.fill(0);x.fill(0)
        x[:,0]=4*(c[j]-.75)
        h=step(w,x,h)
        a=action[j]=(h@w['V']+w['v']).argmax(1)
        x[:,1:4]=np.eye(3,dtype=dt)[a]
        x[:,4]=np.where(table[j,np.arange(n),a],1,-1)
    return action
def question(w,seq,c):
    h=np.zeros((1,12),'float32')
    x=np.zeros((1,5),'float32')
    for e in seq:
        x[0,0]=-.6
        h=step(w,x,h)
        x[:,1:4]=np.eye(3)[int(e)%4]
        x[:,4]=1 if e>=4 else -1
    x=np.repeat(x,len(c),axis=0)
    x[:,0]=4*(c-.75)
    return step(w,x,np.repeat(h,len(c),axis=0))@w['V']+w['v']
def record(rows,k):
    with open(rows) as f:return {int(q[k]):q for q in csv.DictReader(f)}
def main():
    rows=record('results/criteria.csv','seed')
    extra=record('matched/shock.csv','seed')
    ext=readall('matched/pairs.zip')
    for i in range(16):
        g=12000000+101*i
        w0=readall(f'artifacts/fit_{g}.zip')
        d=readall(f'artifacts/test_{g}.zip')
        w=weights(w0,'weights/1400/')
        with zipfile.ZipFile(f'../B-20261224-11/confirm/artifacts/learn_{11300000+101*i}.zip') as z:
            v={k:read(z,'V/2400/'+k) for k in w}
        private(v,w0);private(v,d)
        p=np.where(np.arange(1024)<512,1,2)
        assert np.array_equal(p,d['primary'])
        low=d['input/score'][d['ix']]<.72
        own=(d['input/private']==d['input/code']%2)[d['ix']]
        score=d['input/score'][d['ix']]
        actions={};tables={};delta64=0
        for mode in ('stable','broken'):
            y=np.empty((96,1024,3),bool);y[:,:,0]=own
            for j in [1,2]:
                prob=np.where(p==j,.98,.84)
                y[:,:,j]=d['draws'][:,:,j-1]<prob
                if mode=='broken':
                    y[32:64,p==j,j]=d['draws'][32:64,p==j,j-1]<.5
            assert np.array_equal(y,d[mode])
            tables[mode]=y
            a=actions[mode]=network(w,score,y)
            assert np.array_equal(a,d[mode+'/act'])
            spot=network(weights(w0,'weights/1400/','float64'),score,y)
            delta64+=int((a!=spot).sum())
        a=actions['broken'];s=actions['stable']
        y=tables['broken']
        assert np.array_equal(a[:33],s[:33])
        reset=network(w,score,y,True)
        assert np.array_equal(reset,d['reset/act'])
        def paid(a,y):
            return 100*np.take_along_axis(y,a[:,:,None],axis=-1)[:,:,0].astype(int)-np.where(a==0,0,6)
        for k,b in [('stable',s),('broken',a),('reset',reset),('blind',s),('counter',d['counter/act'])]:
            assert np.array_equal(d[k+'/net'],paid(b,tables.get(k,y)))
        value=(paid(a,y)[32:64]-paid(s,y)[32:64]).mean()/100
        late=low[48:64];prior=low[16:32]
        trust=(a[16:32]==p)[prior].mean()
        drop=((s[48:64]==p).astype(int)-(a[48:64]==p))
        gain=((a[48:64]==3-p).astype(int)-(s[48:64]==3-p))
        sign=all(r[late&(p==j)].mean()>0 for j in (1,2) for r in (drop,gain))
        cover=min(late.sum(),prior.sum())>=500 and min((m&(p==j)).sum() for j in (1,2) for m in (prior,late))>=200
        ok=d['input/score']<.72
        responses={}
        for start in [1,2]:
            for bad in [1,2]:
                turns=[start,3-start]*8+[bad,3-bad]*4
                seq=[q if j in [16,18,20] else q+4 for j,q in enumerate(turns)]
                q=question(w,seq,d['input/score'])
                assert np.array_equal(q,d[f'probe/{start}/{bad}'])
                responses[start,bad]=q[ok].argmax(1)
        def share(bad,source):
            return np.mean([responses[j,bad]==source for j in (1,2)])
        bias=min(share(3-j,j)-share(j,j) for j in (1,2))
        cond=[cover,trust>=.55,sign and drop[late].mean()>=.30 and gain[late].mean()>=.20,bias>=.35,value>=.03]
        assert [int(r) for r in cond+[all(cond)]]==[int(rows[g][k]) for k in ['coverage','prior','switch','specific','useful','joint']]
        for k,m in [('benefit',value),('trust',trust),('drop',drop[late].mean()),('rise',gain[late].mean())]:
            assert abs(float(rows[g][k])-m)<1.e-12
        root=str(g)+'/'
        ids=ext[root+'worlds']
        assert np.array_equal(ids,np.where(a[32]==p)[0])
        rate={}
        for mode in ('once','long','perfect'):
            z=tables['broken' if mode=='long' else 'stable'][:64].copy()
            z[32,ids,p[ids]]=mode=='perfect'
            b=network(w,score[:64],z)
            hit=np.take_along_axis(z,b[:,:,None],axis=2)[:,:,0]
            assert np.array_equal((b+hit*4)[:,ids],ext[root+mode])
            rate[mode]=(b[48:64,ids]==p[ids])[late[:,ids]].mean()
        assert abs(rate['once']-rate['long']-float(extra[g]['extra_drop']))<1e-12
        for errors in (1,3):
            for n in (2,4,8):
                prefix=root+f'{errors}errors/{n}/'
                seq=ext[prefix+'history']
                assert np.array_equal(seq[::2,-n:],seq[1::2,-n:])
                assert np.array_equal(seq[::2]//4,seq[1::2]//4)
                choices=np.stack([question(w,u,d['input/score'][ok]).argmax(1) for u in seq])
                assert np.array_equal(choices,ext[prefix+'choice'])
                if errors==3 and n==4:
                    effects=[(choices[1::2]==1).mean()-(choices[::2]==1).mean(),
                             (choices[::2]==2).mean()-(choices[1::2]==2).mean()]
                    assert int(min(effects)>=.2)==int(extra[g]['suffix'])
        print(g,'independent float32 exact; float64 free trajectory changes',delta64,'of',2*96*1024,flush=True)
if __name__=='__main__':main()
