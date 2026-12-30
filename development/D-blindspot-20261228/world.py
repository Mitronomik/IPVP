"""Exogenous streams. No random calls in the acting policy."""
from model import *
def draw(g,n,cycles,train):
    def group():
        return g.random((cycles,n,3)).argsort(axis=2).transpose(0,2,1).reshape(3*cycles,n).astype('u1')
    group0,shuffled=group(),group()
    start=g.integers(6 if train else 8,15 if train else 13,n,dtype='u1')
    damaged=g.integers(3,size=n,dtype='u1')
    good=g.integers(1,3,n,dtype='u1')
    kind=g.choice(4,n,p=[.60,.15,.15,.10]).astype('u1') if train else np.zeros(n,'u1')
    shape=group0.shape
    y=g.integers(2,size=shape,dtype='u1')
    a=g.random(shape)
    b=g.random(shape)
    c=g.random(shape)
    # The same uniform variate produces the usual and the blind answer.
    bits=y+2*(a<.05)+4*(a<.5)+8*(b<.10)+16*(b<.5)+32*(c<.10)+64*(c<.5)
    return dict(order=group0,shuffled=shuffled,start=start,damaged=damaged,good=good,kind=kind,bits=bits.astype('u1'))
def panel(d,case):
    cycle=np.arange(len(d['order']))[:,None]//3
    kind=d['kind']
    special=(d['order']==d['damaged'])&(cycle>=d['start'])
    if case=='stable':special[:]=False
    if case=='restore':special&=cycle<24
    if case=='train':special&=kind!=3
    if case=='train':groups=np.where(kind==2,d['shuffled'],d['order'])
    else:groups=d['shuffled'] if case=='scatter' else d['order']
    good=d['good']
    if case in ('B','C'):good=np.full_like(good,1 if case=='B' else 2)
    if case=='reverse':good=np.where(cycle>=24,3-good,good)
    effective=special&(kind!=1)&(case!='dead')
    b=d['bits']
    err=np.stack([np.where(special,b>>2,b>>1),np.where(effective&(good==1),b>>3,b>>4),
                   np.where(effective&(good==2),b>>5,b>>6)],axis=-1)&1
    return groups,err
def training(g):
    d=draw(g,96,32,True)
    groups,e=panel(d,'train')
    a=g.choice(3,size=groups.shape,p=[.60,.20,.20]).astype('u1')
    loss=np.take_along_axis(e,a[...,None],axis=-1)[...,0]
    return dict(**d,code=(groups*3+a)*2+loss)
