"""Five additive paths, an independent witness and a menu of controlled comparisons."""
import numpy as np
from scipy.linalg import hadamard
from scipy.special import expit
CODES=hadamard(8).astype('i1')
N=128
# W, S, M, P, C, B, N. Methods: 0 independent, 1 echo, 2 collinear,
# 3 two clusters, 4 and 5 are additional echo variants.
def initial(seed,w):
    rng=np.random.default_rng(seed)
    return np.r_[.74,0.,rng.uniform(-1.,1.,8),w,.50]

def slot(j,key):
    return np.where(j<2,j,np.where(j==2,key+2,np.where(j==3,10,11)))

def predict(state,x,key,meter):
    r=np.arange(len(key))
    # x3 is the bounded activation. The physical stimulus is its inverse tanh.
    drive=np.arctanh(x[:,:,3])
    base=.15*x[:,:,0]-.10*x[:,:,1]
    left=base-.5*x[:,:,4]
    right=base+.5*x[:,:,4]
    return (state[:,0,None]*x[:,:,0]+(1.+meter[:,None])*x[:,:,1]+state[:,1,None]*x[:,:,1]
            +state[r,key+2,None]*x[:,:,2]+state[:,10,None]*np.tanh(drive)
            +(1.-state[:,11,None])*left+state[:,11,None]*right)

def target(base,x,key,world):
    return predict(base,x,key,np.zeros(len(key)))-world[:,None]*x[:,:,0]

def edit(state,key,loc,step):
    out=state.copy()
    ix=np.arange(len(key))
    out[ix,slot(loc,key)]+=np.where(loc==5,0.,step)
    out[:,11]=np.clip(out[:,11],0.,1.)
    return out

def patterns(rng,kind):
    n=len(kind)
    cols=rng.random((n,8)).argsort(1)[:,:5].copy()
    cols[np.isin(kind,[2,4]),1:]=cols[np.isin(kind,[2,4]),:1]
    two=np.isin(kind,[3,5])
    cols[two,2:]=cols[two][:,[0,1,1]]
    rows=rng.random((n,8)).argsort(1)
    # Simultaneous permutations preserve orthogonality or exact equality.
    cols=np.take_along_axis(cols,rng.random((n,5)).argsort(1),axis=1)
    return CODES[rows[:,:,None],cols[:,None,:]]

def calibration(rng,kind):
    echo=np.isin(kind,[1,4,5])
    n=len(kind)
    pushes=20*(2*rng.integers(2,size=(n,4),dtype='i1')-1)
    return pushes*echo[:,None]+rng.integers(-2,3,(n,4),dtype='i1')

def random_training(seed,n):
    rng=np.random.default_rng(seed)
    fault=rng.integers(7,size=n,dtype='i1')
    kind=rng.integers(4,size=n,dtype='i1')
    amp=rng.choice(np.array([-36,-28,-20,20,28,36],'i1'),n)
    alarm_noise=rng.integers(-3,4,(n,6),dtype='i1')
    cal=calibration(rng,kind)
    code=patterns(rng,kind)
    err=rng.integers(-3,4,(n,8),dtype='i1')
    return dict(fault=fault,kind=kind,amp=amp,alarm_noise=alarm_noise,cal=cal,
                bits=np.packbits(code>0,axis=1)[:,0],err=err)

def random_test(seed):
    rng=np.random.default_rng(seed)
    kind=rng.random((N,6)).argsort(1).astype('i1')
    amp=rng.choice(np.array([-38,-32,-24,-18,18,24,32,38],'i1'),N)
    key=rng.integers(8,size=N,dtype='i1')
    code=patterns(rng,kind.ravel()).reshape(N,6,8,5)
    cal=calibration(rng,kind.ravel()).reshape(N,6,4)
    err=rng.integers(-3,4,(N,6,8),dtype='i1')
    alarm_noise=rng.integers(-3,4,(N,6),dtype='i1')
    ordinary=2*rng.integers(2,size=(N,6),dtype='i1')-1
    fresh=rng.choice(np.array([-8,-6,-4,-2,2,4,6,8],dtype='i1'),size=(N,32,5))
    archive=rng.choice(np.array([-8,-6,-4,-2,2,4,6,8],dtype='i1'),size=(N,32,5))
    uniform=rng.integers(6,size=N,dtype='i1')
    return dict(kind=kind,amp=amp,key=key,code=code,cal=cal,err=err,alarm_noise=alarm_noise,
                ordinary=ordinary,fresh=fresh,archive=archive,uniform=uniform)

def start(base,d):
    f=np.tile(np.arange(7,dtype='i1'),N)
    r=np.arange(len(f))
    expand=lambda x:np.repeat(x,7,axis=0)
    key=expand(d['key'])
    amp=expand(d['amp'])/100.
    init=np.broadcast_to(base,(len(f),len(base))).copy()
    faulty=edit(init,key,f,np.where((f>=2)&(f<=4),amp,0.))
    world=np.where(f==0,amp,0.)
    meter=np.where(f==1,amp,0.)
    sign=expand(d['ordinary'])
    x=np.repeat(.5*sign[:,:,None],5,axis=2)
    witness=target(init,x,key,world)-np.where(f==5,amp,0.)[:,None]*x[:,:,0]
    residual=predict(faulty,x,key,meter)-witness
    raw=np.round(2.*residual*sign,10)+expand(d['alarm_noise'])/100.
    alarm=raw.mean(1)
    assert np.all(alarm.reshape(N,7)[:,:6]==alarm.reshape(N,7)[:,:1])
    return f,key,init,faulty,world,meter,alarm
