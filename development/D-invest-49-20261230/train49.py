"""D49. Second position is the sampled action. Save the original reader identity."""
from model import *

def permute(stream,b,n):
    return rng(stream,b).integers(2,size=(12,n),dtype='i1')

def train(a,s,env,swaps):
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
            shift=swaps[b-1,j]
            rotated=np.tile(shift,2).astype(bool)
            x[rotated,16:]=x[rotated,16:][:,::-1]
            xx=x.reshape(2,128,18)
            vals=[gate(tb,xb) for tb,xb in zip(t,xx)]
            pr=np.stack([r[0] for r in vals])
            g=(u[j]<pr).astype('i1')
            choose=(g^shift).ravel()
            op=np.where(choose,l,o)
            win=((op==(e//2)%2)|((e&4)>0)).astype('i1')
            reward=2*win-1
            prev=(p,op^p,reward)
            feed=reward.reshape(2,128).copy()
            feed[1]=np.roll(feed[1],1)
            ad.append((feed-.5)*(o!=l).reshape(2,128))
            xs.append(xx);fs.append(np.stack([r[1] for r in vals]))
            ps.append(pr);gs.append(g)
            logs.append((o+2*l+4*choose+8*win).reshape(2,128))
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
    save(f'mix{a}{s}',path=np.array(path),digest=np.array(dig),m=m,v=v,stats=np.array(stats),code=np.array(codes))
    print(a,s,'X/Z last 32 mean reward',np.mean(stats[-32:],axis=0)[:,0],flush=True)

if __name__=='__main__':
    check()
    env=read('train')['env']
    order=np.stack([permute(490,b,128) for b in TRAIN])
    save('order',bits=order)
    for a,s in itertools.product(ARMS,SEEDS):train(a,s,env,order)
