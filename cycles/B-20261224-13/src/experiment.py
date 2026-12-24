"""Cycle 13. Only the two noisy views go to the optimizer."""
from pathlib import Path
import numpy as np
from scipy.special import expit
import sys, hashlib, zipfile, io, json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-07'/'src'))
from mind import Weights,save
H=16
B,T,STEPS=96,24,1200
W,L=3072,32
ARMS=('R','D')
MAIN=(.1,.30,.05,5/18)
OTHER=(.15,.26,.08,3/14)
def seed(i):
    assert i in range(21)
    return 13100000+101*i if i<5 else 13200000+101*(i-5)
def bits(code):return ((code[...,None]>>np.arange(3,dtype='uint8'))&1).astype('uint8')
def encode(x):return (x@np.array([1,2,4],dtype='uint8')).astype('uint8')
def sign(x,dtype='float32'):return 2*x.astype(dtype)-1
def channel(c):return np.arange(3)[None,:]==c[:,None]
def flip(rng,shape,p):return rng.random(shape)<p
def reading(rng,y,c,mode,pars=MAIN):
    e,s,p,k=pars
    shared=flip(rng,y.shape,k)&mode
    indiv=flip(rng,(*y.shape,3),e)
    odd=flip(rng,y.shape,np.where(mode,p,s))
    return y[...,None]^np.where(channel(c),odd[...,None],indiv^shared[...,None])
def train_data(rng):
    # Local labels and generator parameters are discarded at this boundary.
    y=rng.integers(2,size=(T,B),dtype='uint8')
    c=rng.integers(3,size=B,dtype='uint8')
    mode=rng.integers(2,size=B,dtype='uint8').astype(bool)
    a=reading(rng,y,c,mode);b=reading(rng,y,c,mode)
    return encode(a)+8*encode(b)
def roles(rng):
    return rng.permutation(np.repeat(np.arange(3,dtype='uint8'),W//3))
def paired(rng,pars=MAIN):
    e,s,p,k=pars
    c=roles(rng)
    y=rng.integers(2,size=(L+1,W),dtype='uint8')
    common=flip(rng,y.shape,k)
    ys=y^common
    ind=flip(rng,(*y.shape,3),e)
    odd=flip(rng,y.shape,p)
    x=np.where(channel(c),(y^odd)[...,None],ys[...,None]^ind)
    a=reading(rng,ys[:-1],c,False,pars)
    b=reading(rng,y[:-1],c,True,pars)
    return dict(first=encode(x),S=encode(a),P=encode(b),c=c,truth_S=ys,truth_P=y,
                common=common,odd_flip=odd,pair_flip=encode(ind))
def twin(rng):
    c=roles(rng)
    u=rng.integers(2,size=(L+1,W),dtype='uint8')
    v=u^flip(rng,u.shape,.30)
    def draw(n):
        return encode(np.where(channel(c),v[:n,:,None],u[:n,:,None])^
                      flip(rng,(n,W,3),np.where(channel(c),.05,.10)))
    return dict(first=draw(L+1),past=draw(L),c=c,U=u,V=v)
def features(arm,a,b):
    if arm=='R':return np.concatenate((a,b),axis=-1)
    assert arm=='D'
    return a*b

class Network(Weights):
    # The only scalar target is the fraction of ones in a fresh noisy triple.
    def __init__(self,g,arm,dtype='float32'):
        self.d=H;self.arm=arm;self.width=6 if arm=='R' else 3
        rng=np.random.default_rng(g)
        def w(a,b):return rng.normal(0,(2/(a+b))**.5,(a,b))
        self.init(dict(W=w(H+self.width,2*H),b=np.r_[np.ones(H),np.zeros(H)],
                       U=w(H+self.width,H),u=np.zeros(H),V=w(H,3)*.25,v=np.zeros(3)),dtype)
    def loss(self,packed):
        a,b=sign(bits(packed%8),self.dtype),sign(bits(packed//8),self.dtype)
        t,n=a.shape[:2]
        # At time j only previous observations have entered h[j].
        _,cache=self.gru(features(self.arm,a[:-1],b[:-1]),grad=True)
        h=np.zeros((t,n,H),self.dtype)
        for j,(xx,_,z,_,candidate) in enumerate(cache):
            h[j+1]=candidate+z*(xx[:,self.width:]-candidate)
        coeff=h@self.p['V']+self.p['v']
        logits=(a*coeff).sum(2)
        target=(b.mean(2)+1)*.5
        loss=(np.logaddexp(0.,logits)-target*logits).mean()
        dy=(expit(logits)-target)/(n*t)
        dw=a*dy[:,:,None]
        self.zero()
        self.g['V']+=h.reshape(-1,H).T@dw.reshape(-1,3)
        self.g['v']+=dw.sum(axis=(0,1))
        grad=dw@self.p['V'].T
        delta=0
        for j in reversed(range(t-1)):
            X,Y,z,r,candidate=cache[j]
            prev=X[:,self.width:]
            d=delta+grad[j+1]
            du=d*(1-z)*(1-candidate*candidate)
            self.g['U']+=Y.T@du;self.g['u']+=du.sum(0)
            dh=du@self.p['U'][self.width:].T
            dg=np.hstack((d*(prev-candidate)*z*(1-z),dh*prev*r*(1-r)))
            self.g['W']+=X.T@dg;self.g['b']+=dg.sum(0)
            delta=d*z+dh*r+dg@self.p['W'][self.width:].T
        return float(loss),logits
    def predict(self,first,repeat):
        a=sign(bits(first),self.dtype)
        b=sign(bits(repeat),self.dtype)
        assert len(a)==len(b)+1
        h=np.zeros((a.shape[1],H),self.dtype)
        saved=[];scores=[]
        # History length k always evaluated on the same last (new) object.
        for j in range(len(a)):
            w=h@self.p['V']+self.p['v']
            scores.append((a[-1]*w).sum(1))
            if j in (0,1,8,16,32):saved.append(h.copy())
            if j<len(b):h=self.gru(features(self.arm,a[j:j+1],b[j:j+1]),h)[0]
        return np.array(scores),np.array(saved),w

def train(i,replay=None):
    g=seed(i);rng=np.random.default_rng(g+11)
    team=[Network(g,arm) for arm in ARMS]
    out={}
    for obj in team:obj.snapshot(out,obj.arm+'/0')
    views=np.empty((STEPS,T,B),'uint8')
    losses=np.empty((STEPS,2))
    digest=hashlib.sha256()
    for j in range(STEPS):
        rec=train_data(rng)
        if replay is not None:
            assert np.array_equal(rec,replay[j])
            rec=replay[j]
        views[j]=rec
        for k,obj in enumerate(team):
            losses[j,k],logits=obj.loss(rec)
            digest.update(logits.astype('<f4').tobytes())
            obj.step()
            if j+1 in (STEPS//2,STEPS):obj.snapshot(out,obj.arm+'/'+str(j+1))
    out.update(views=views,loss=losses)
    return out,digest.hexdigest()
def restore(i,arm,weights):
    model=Network(seed(i),arm)
    model.p={k:weights[f'{arm}/{STEPS}/'+k] for k in model.p}
    return model
def evaluate(i,weights):
    g=seed(i)
    tests={'main':paired(np.random.default_rng(g+21)),'transfer':paired(np.random.default_rng(g+31),OTHER),
           'twins':twin(np.random.default_rng(g+41))}
    out={}
    for group,data in tests.items():
        out.update({group+'/'+k:a for k,a in data.items()})
        for arm in ARMS:
            model=restore(i,arm,weights)
            for tag in (('S','P') if group!='twins' else ('past',)):
                prefix=f'{group}/{arm}/{tag}/'
                first=data['first'];repeat=data[tag]
                scores,states,w=model.predict(first,repeat)
                out[prefix+'logits']=scores if group=='main' else scores[[-1]]
                if group=='main':
                    out[prefix+'state']=states
                    out[prefix+'rotated']=model.predict(first,np.roll(repeat,1,axis=0))[0][-1]
                out[prefix+'coeff']=w
                prediction=(scores[-1]>=0).astype('uint8')
                out[prefix+'answer']=prediction
                out[prefix+'accused']=encode(bits(first[-1])^prediction[:,None])
    return out
def dump(path,meta,data):
    if path.exists():raise FileExistsError(path)
    for k,v in data.items():assert np.isfinite(v).all(),k
    save(path,{**meta,'status':'complete'},data)
def read(path):
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        return {k[:-4]:np.load(io.BytesIO(z.read(k)),allow_pickle=False) for k in z.namelist() if k.endswith('.npy')},json.loads(z.read('metadata.json'))
def same(x,y):
    assert x.keys()==y.keys()
    for k,u in x.items():
        v=y[k]
        assert u.dtype==v.dtype and u.shape==v.shape and u.tobytes()==v.tobytes(),k
def run(i,mode):
    g=seed(i);path=Path(f'artifacts/fit_{g}.zip');test=Path(f'artifacts/test_{g}.zip')
    assert mode in ('fit','verify')
    if mode=='fit':assert not path.exists() and not test.exists()
    learn,digest=train(i,None if mode=='fit' else read(path)[0]['views'])
    if mode=='fit':
        dump(path,dict(g=g,index=i,train=g+11,steps=STEPS,length=T,batch=B,width=H,arms=ARMS,
                       train_logits_sha256=digest,world=MAIN),learn)
    stored,meta=read(path);same(learn,stored);assert meta['train_logits_sha256']==digest
    data=evaluate(i,stored)
    if mode=='fit':
        dump(test,dict(g=g,index=i,main=g+21,transfer=g+31,twins=g+41,laws=[MAIN,OTHER],n=W,
                       history=L,states_after=[0,1,8,16,32]),data)
    same(data,read(test)[0])
    print(i,g,mode,'exact array match',flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
