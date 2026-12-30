"""Frozen D47 actors, on-policy neural router. All decisions are in the native interface."""
from core import *
import sys
TRAIN=range(1,385)
TEST=range(4001,4013)
WORLDS=('F','I','noise','FI','IF')
POL=('O','H','G','Y','R','S','W','P')
def operands(a,s):
    v=read('weights')[a+str(s)]
    new=read('fit'+a+str(s))['new']
    w,u=restore(v),restore(new)
    for i in range(4):assert w[i].tobytes()==u[i].tobytes()
    for i in (4,5):assert w[i][...,2].tobytes()==u[i][...,2].tobytes()
    return w,u[4][:,:2],u[5][:2]
def observe(net,a,p,prev,h):
    w,c,d=net
    x=features(a,p,prev)
    h,y,_=step(w,x,h)
    o=(y[:,0]<y[:,1]).astype('i1')
    y=h@c+d
    l=(y[:,0]<y[:,1]).astype('i1')
    inp=np.column_stack([h,x,2*o-1,2*l-1])
    if a=='Slot':o^=p;l^=p
    return h,inp,o,l # recommendations now in F/I
def theta(s):
    r=rng(481,s)
    return np.r_[r.normal(size=288)/np.sqrt(18),np.zeros(16),r.normal(size=16)/4,0.]
def gate(t,x):
    f=np.tanh(x@t[:288].reshape(18,16)+t[288:304])
    z=f@t[304:320]+t[320]
    return 1/(1+np.exp(-z)),f
def gradient(t,x,f,p,g,adv):
    dz=(g-p)*adv/len(g)
    df=(dz[:,None]*t[304:320])*(1-f*f)
    return np.r_[(x.T@df).ravel(),df.sum(0),f.T@dz,dz.sum()]
def advance(z,b):
    truth=(z['noise']>=np.where(z['regime']<.5,.9,.1)).astype('i1')
    return z['p']+2*truth+4*z['coin']+8*(z['regime']>=.5).astype('i1')
def train(a,s,env):
    net=operands(a,s)
    t=np.stack([theta(s)]*2);m=np.zeros_like(t);v=m.copy()
    path=[t.copy()];stats=[];codes=[];dig=[]
    for b,tape_b in zip(TRAIN,env,strict=True):
        u=rng(482,s*1000+b).random((12,128))
        prev=None;h=np.zeros((256,12))
        xs=[];fs=[];ps=[];gs=[];ad=[];logs=[]
        for j,row in enumerate(tape_b):
            e=np.tile(row,2);p=e%2
            h,x,o,l=observe(net,a,p,prev,h)
            xx=x.reshape(2,128,18)
            vals=[gate(tb,xb) for tb,xb in zip(t,xx)]
            pr=np.stack([r[0] for r in vals])
            g=(u[j]<pr).astype('i1')
            op=np.where(g.ravel(),l,o)
            win=((op==(e//2)%2)|((e&4)>0)).astype('i1')
            reward=2*win-1
            prev=(p,op^p,reward)
            feed=reward.reshape(2,128).copy()
            feed[1]=np.roll(feed[1],1)
            ad.append((feed-.5)*(o!=l).reshape(2,128))
            xs.append(xx);fs.append(np.stack([r[1] for r in vals]))
            ps.append(pr);gs.append(g)
            logs.append((o+2*l+4*g.ravel()+8*win).reshape(2,128))
        dv=np.stack([gradient(t[k],*(np.concatenate([v[k] for v in arr]) for arr in (xs,fs,ps,gs,ad))) for k in (0,1)])
        m=.9*m+.1*dv;v=.999*v+.001*dv**2
        t+=.005*(m/(1-.9**b))/(np.sqrt(v/(1-.999**b))+1e-8)
        assert np.isfinite(t).all()
        dig.append(np.frombuffer(hashlib.sha256(t.tobytes()).digest(),dtype='u1'))
        if b%8==0:path.append(t.copy())
        log=np.stack(logs,axis=1)
        codes.append(log)
        stats.append(np.stack([2*(log//8).mean((1,2))-1,((log//4)%2).mean((1,2)),
            ((log%2)!=((log//2)%2)).mean((1,2)),np.mean(ps,axis=(0,2)),np.linalg.norm(dv,axis=1)],1))
    save(f'router{a}{s}',path=np.array(path),digest=np.array(dig),m=m,v=v,stats=np.array(stats),code=np.array(codes))
    print(a,s,'G/Y last 32 mean reward',np.mean(stats[-32:],axis=0)[:,0],flush=True)
def route(a,s):
    return read(f'router{a}{s}')['path'][-1]
def main():
    check()
    env=np.stack([advance(tape(480,b,128),b) for b in TRAIN])
    save('train',env=env)
    for a,s in itertools.product(ARMS,SEEDS):train(a,s,env)
if __name__=='__main__':main()
