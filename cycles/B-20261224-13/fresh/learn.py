"""One controlled change to the predictive target. Observed histories stay identical."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from report import *
def newseed(i):
    assert i in range(16)
    return 13300000+101*i
def training_views(rng):
    y=rng.integers(2,size=(T,B),dtype='uint8')
    c=rng.integers(3,size=B,dtype='uint8')
    mode=rng.integers(2,size=B,dtype='uint8').astype(bool)
    x=reading(rng,y,c,mode)
    ordinary=np.where(channel(c)^mode[:,None],x,reading(rng,y,c,mode))
    fresh=reading(rng,y,c,mode)
    return encode(x)+8*encode(ordinary),encode(fresh)
class NewTarget(Network):
    # Same gradients as experiment.Network. Only the desired repeat can differ.
    def loss(self,packed,next_read):
        a,b=sign(bits(packed%8),self.dtype),sign(bits(packed//8),self.dtype)
        t,n=a.shape[:2]
        # At time j only previous observations have entered h[j].
        _,cache=self.gru(features(self.arm,a[:-1],b[:-1]),grad=True)
        h=np.zeros((t,n,H),self.dtype)
        for j,(xx,_,z,_,candidate) in enumerate(cache):
            h[j+1]=candidate+z*(xx[:,self.width:]-candidate)
        coeff=h@self.p['V']+self.p['v']
        logits=(a*coeff).sum(2)
        target=bits(next_read).astype(self.dtype).mean(2)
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
def train_pair(i,replay=None):
    g=newseed(i);rng=np.random.default_rng(g+11)
    team=[Network(g,'R'),NewTarget(g,'R')]
    out={}
    for k,obj in zip('EF',team):obj.snapshot(out,k+'/0')
    views=np.empty((STEPS,T,B),'uint8')
    fresh=np.empty_like(views)
    losses=np.empty((STEPS,2))
    digest=hashlib.sha256()
    for j in range(STEPS):
        rec,target=training_views(rng)
        if replay is not None:
            assert np.array_equal(rec,replay['views'][j]) and np.array_equal(target,replay['third'][j])
            rec,target=replay['views'][j],replay['third'][j]
        views[j]=rec;fresh[j]=target
        for k,obj in enumerate(team):
            losses[j,k],logits=obj.loss(rec) if k==0 else obj.loss(rec,target)
            digest.update(logits.astype('<f4').tobytes())
            obj.step()
            if j+1 in (STEPS//2,STEPS):obj.snapshot(out,'EF'[k]+'/'+str(j+1))
    out.update(views=views,third=fresh,loss=losses)
    return out,digest.hexdigest()
def rollout(i,learnt):
    g=newseed(i);d=paired(np.random.default_rng(g+21))
    for j,tag in enumerate(('S','P')):
        retain=channel(d['c'])^bool(j)
        d[tag+'_echo']=encode(np.where(retain,bits(d['first'][:-1]),bits(d[tag])))
    for arm in 'EF':
        obj=Network(g,'R')
        obj.p={k:learnt[f'{arm}/{STEPS}/'+k] for k in obj.p}
        for tag in ('S','P'):
            for mode in ('echo','clean'):
                key=arm+'/'+mode+'/'+tag+'/'
                score,state,w=obj.predict(d['first'],d[tag+('_echo' if mode=='echo' else '')])
                d[key+'logits']=score[-1]
                d[key+'h']=state[-1]
                d[key+'answer']=(score[-1]>=0).astype('uint8')
                d[key+'accused']=encode(bits(d['first'][-1])^d[key+'answer'][:,None])
    return d
def run(i,mode):
    assert mode in ('fit','verify')
    g=newseed(i)
    p=Path(f'artifacts/fit_{g}.zip');q=Path(f'artifacts/test_{g}.zip')
    if mode=='fit':assert not p.exists() and not q.exists()
    learn,digest=train_pair(i,None if mode=='fit' else read(p)[0])
    if mode=='fit':dump(p,dict(seed=g,arms=['E','F'],train=g+11,steps=STEPS,batch=B,length=T,logits_sha256=digest),learn)
    stored,meta=read(p);same(learn,stored);assert meta['logits_sha256']==digest
    data=rollout(i,stored)
    if mode=='fit':dump(q,dict(seed=g,test=g+21,n=W,history=L,law=MAIN),data)
    same(data,read(q)[0]);print(i,g,mode,'exact array match',flush=True)
def check():
    rng=np.random.default_rng(13335103)
    rec,y=training_views(rng)
    a=Network(99,'R','float64');b=NewTarget(99,'R','float64')
    assert all(np.array_equal(a.p[k],b.p[k]) for k in a.p)
    loss,z=a.loss(rec)
    l,u=b.loss(rec,rec//8)
    assert abs(loss-l)<1.e-12 and np.array_equal(z,u)
    assert max(np.max(abs(a.g[k]-b.g[k])) for k in a.p)<1e-12
    loss,u=b.loss(rec,y)
    assert np.array_equal(z,u)
    grad={k:v.copy() for k,v in b.g.items()};err=[]
    for k,v in b.p.copy().items():
        direction=rng.normal(size=v.shape);direction/=np.linalg.norm(direction)
        b.p[k]=v+1.e-5*direction;hi=b.loss(rec,y)[0]
        b.p[k]=v-1.e-5*direction;lo=b.loss(rec,y)[0]
        b.p[k]=v
        err.append(abs((hi-lo)/2.e-5-(grad[k]*direction).sum()))
    assert max(err)<1.e-7
    print('Same initial weights, history and logits. Matched gradients on identical targets. Max error',max(err))
if __name__=='__main__':
    if sys.argv[1]=='check':check()
    else:run(int(sys.argv[1]),sys.argv[2])
