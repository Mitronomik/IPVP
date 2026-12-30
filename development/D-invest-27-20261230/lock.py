from market import *
from policy import top,mask
def freeze(b):
    z=read(f'bank{b}');p=read(f'plan{b}')
    w,x=nominate(p['f'],p['p'],z['ids63'].reshape(-1,63))
    d=np.stack([assign(s,x[i])[-1][0,:2] for i,s in enumerate(SEEDS)])
    X=context(x)[:,:2]
    a=np.stack([score(read(f'Own{s}'),X[i]) for i,s in enumerate(SEEDS)])
    initial=a.reshape(5,2,24,2).swapaxes(2,3)
    coin=rng(b,30).random((5,2,2,3,4,24))
    save(f'lock{b}',who=w,x=X,budget=d,prior=a,initial=mask(initial,top(initial)),coin=coin)
    print(b,len(np.unique(w)))
if __name__=='__main__':
    for b in BLOCK:freeze(b)
