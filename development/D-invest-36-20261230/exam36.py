"""No test-policy learning. D35 physics, fresh independent base tapes."""
from common import *

def tape(b):
    r=np.random.default_rng([2026123036,2,b]);d=(64,32)
    return dict(p=r.integers(2,size=d,dtype='i1'),bit=base.signs(r,d),
                row=r.choice(old('test_pool')['eligible'],size=d).astype('i2'),
                z=r.random(d)<.35,fake=r.random((*d,3))<.35,noise=r.random(d)<.1,
                tau=r.integers(16,33,32,dtype='i1'),early=r.integers(12,17,32,dtype='i1'),
                late=r.integers(32,37,32,dtype='i1'))

def play(flat,w,mode):
    p,m,pay,_,_=flat
    if mode.startswith('free'):
        return prev.prev.play(flat,w,mode.split('_')[1] if '_' in mode else 'native')
    x=base.obs(p);n=p.shape[1];idx=np.arange(n)
    if mode=='all_reset':x[:,:,1:]=0
    h=np.zeros((n,12));out=[]
    for t in range(T):
        if mode=='all_reset':h.fill(0)
        h,y,_=base.step(w,x[t],h)
        assert np.isfinite(y).all()
        act=y[:,:3].argmax(1)
        if mode=='P':act=np.where(p[t],act,3)
        msg=m[t,idx,act];g=pay[t,idx,act]
        out.append(token(act,msg,g))
        if mode=='all_masked':g=np.where(g<0,39,g)
        if mode!='all_reset':base.feedback(x,t,idx,act,msg,g)
    return np.stack(out)

def alternatives(env):
    p,m,y,a,live=env
    at=np.zeros_like(p[0]);by=np.zeros_like(p[0])
    out=[]
    for i,now in enumerate(p):
        acts=np.stack([np.full_like(now,3),np.zeros_like(now),np.where(now,0,3),
                       at,np.where(now,by,3),live[i]],axis=-1)
        out.append(acts)
        loss=np.take_along_axis(y[i],acts,-1)<0
        at=(at+loss[...,3])%3
        by=(by+(loss[...,4]&(now>0)))%3
    return np.array(out,dtype='u1').transpose(4,0,1,2,3)

def netset():
    return [[base.restore((read(f'fit{s}') if arm=='D36' else prior(s))['path'][j//20])
             for s in SEEDS] for arm in ARMS for j in STAGES]
def run(blocks):
    check('LOCK.sha256');nets=netset()
    for b in blocks:
        t=tape(b);save('tape%d'%b,**t)
        save('probe%d'%b,prob=prev.probes(t,nets))
        for panel in PANELS:
            w=prev.environment(t,panel)
            flat=tuple(z.reshape(T,-1,4) if z.ndim==5 else z.reshape(T,-1) for z in w)
            out=np.array([[[play(flat,model,method) for model in group] for method in MODES] for group in nets])
            out=out.reshape(2,2,7,5,T,6,3,32)
            for k,j in enumerate(prev.schedule(t,panel)[0]):
                at=out[:,:,:,:,:j,:,:,k];assert np.all(at==at[...,0:1])
                a=out[:,:,:,:,j,:,:,k]%4;assert np.all(a==a[...,0:1])
            assert (out[:,:,0]%4<3).all()
            assert np.array_equal((out[:,:,2]%4<3),np.broadcast_to(w[0],out[:,:,2].shape))
            save(panel+str(b),selected=out,alt=alternatives(w))
        print(b,'OK',flush=True)
if __name__=='__main__':
    run(BLOCKS if len(sys.argv)==1 else [BLOCKS[int(sys.argv[1])]])
