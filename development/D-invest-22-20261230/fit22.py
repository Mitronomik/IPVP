"""Payoff and incremental value regressions, using the prior training archive only."""
from net import *
def prior_dir(n):
    base=Path('../invest'+str(n))
    if not base.exists():base=Path('../D-invest-'+str(n)+'-20261229')
    return base/'raw'
def training_data(b):
    def part(i):
        with np.load(prior_dir(20)/f'train{b}_{i:02}.npz') as u:
            a,r,t=[gather(u[f's{k}_k'],u[f's{k}_bits']) for k in (2,3,4)]
        order=np.c_[np.arange(32).reshape(8,4),32+np.arange(8)].ravel()
        return np.concatenate([a,r[:,:,:,order]],3),money(t)
    return [np.concatenate(a) for a in zip(*(part(i) for i in range(16)))]
def inputs(x):
    v=x[...,0].sum(-1).mean(2)/20
    return np.concatenate([features(x),np.stack([v.mean(-1),v.std(-1),(v>0).mean(-1)],-1)],-1)
def gate(p,m,f):
    return np.concatenate([np.stack([p,m,p-m,abs(p-m),f[...,0],f[...,0]==.1],-1),f[...,33:]],-1)
def main():
    for b in (1,2):
        x,y=training_data(b)
        F=np.stack([inputs(x[:,:,:,:n]) for n in range(10,51,5)])
        save('training'+str(b),f=F,y=y)
        print(b,F.shape,y.shape,flush=True)
        if b==1:
            for s in SEEDS:
                save(f'A{s}',**fit(F[...,:33].reshape(-1,33),np.tile(y.ravel(),9),s,11,(32,16),20))
        else:
            m=rng(2,13).choice([0.,0.,.05,.15,.30,.60],size=(8,*y.shape))
            for s in SEEDS:
                v=score(read(f'A{s}'),F[...,:33])
                gain=((v[1:]>m).astype(int)-((v[:-1]>m)&(np.arange(8)[:,None,None]>0)).astype(int))*(y-m)
                g=gate(v[:-1],m,F[:-1])
                save(f'G{s}',**fit(g.reshape(-1,9),gain.ravel(),s,12,(16,8),16))
                save(f'target{s}',m=m,p=v,gain=gain)
                print(s,g.shape,flush=True)
if __name__=='__main__':main()
