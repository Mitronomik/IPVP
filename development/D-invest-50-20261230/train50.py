"""M sees the two live recommendations but cannot read h directly."""
from model import *
def ordered(x,swap,mask=False):
    xx=x.copy()
    if mask:xx[:,:12]=0.
    if np.ndim(swap):
        m=swap.astype(bool)
        xx[m,16:]=x[m,16:][:,::-1]
    elif swap:xx[:,16:]=x[:,16:][:,::-1]
    return xx
def train_mask(a,s,env,order):
    net=operands(a,s)
    t=theta(s);m=np.zeros_like(t);v=m.copy()
    path=[t.copy()];stats=[];codes=[];dig=[]
    for b in TRAIN:
        u=rng(482,s*1000+b).random((12,128))
        prev=None;h=np.zeros((128,12));batch=[];log=[]
        for j,e in enumerate(env[b-1]):
            p=e%2
            h,x,o,l=observe(net,a,p,prev,h)
            flip=order[b-1,j]
            xx=ordered(x,flip,True)
            prob,hidden=gate(t,xx)
            pos=(u[j]<prob).astype('i1')
            chosen=pos^flip
            op=np.where(chosen,l,o)
            win=((op==(e//2)%2)|((e&4)>0)).astype('i1')
            reward=2*win-1
            prev=(p,op^p,reward)
            batch.append((xx,hidden,prob,pos,(reward-.5)*(o!=l)))
            log.append(o+2*l+4*chosen+8*win)
        dv=gradient(t,*(np.concatenate(q) for q in zip(*batch)))
        assert (dv[:192]==0).all()
        m=.9*m+.1*dv;v=.999*v+.001*dv**2
        t+=.005*(m/(1-.9**b))/(np.sqrt(v/(1-.999**b))+1e-8)
        assert np.isfinite(t).all() and t[:192].tobytes()==path[0][:192].tobytes()
        dig.append(np.frombuffer(hashlib.sha256(t.tobytes()).digest(),dtype='u1'))
        if b%8==0:path.append(t.copy())
        z=np.stack(log);codes.append(z)
        stats.append([2*(z//8).mean()-1,((z//4)%2).mean(),((z%2)!=((z//2)%2)).mean(),
                      np.mean([q[2] for q in batch]),np.linalg.norm(dv)])
    save(f'mask{a}{s}',path=np.array(path),digest=np.array(dig),m=m,v=v,stats=np.array(stats),code=np.array(codes))
    print(a,s,'384 blocks done, 192 masked weights unchanged',flush=True)
if __name__=='__main__':
    check()
    env=read('train')['env'];order=read('order')['bits']
    for a,s in itertools.product(ARMS,SEEDS):train_mask(a,s,env,order)
