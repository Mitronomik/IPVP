from model import *
from pathlib import Path
from eval import write
import time,sys,json
PROBE=[70241,71357,72451,73547,74653]
def init(seed):
    net=Net(seed)
    net.p['R']=np.random.default_rng(seed+79).normal(0,.25,(net.d,3)).astype('float32')
    net.p['t']=np.zeros(3,'float32')
    for k in ('R','t'):
        net.m[k]=np.zeros_like(net.p[k]); net.s[k]=np.zeros_like(net.p[k])
    return net

def history(s,y):
    return np.stack((binary(np.broadcast_to(s,y.shape)),binary(y)),2)
def extra(a,y):
    return (np.stack((binary(a),binary(y)),1)*(a!=2)[:,None])[None]
def train(net,rng,n=BATCH):
    s=rng.integers(2,size=n);m=rng.integers(2,size=n)
    y=s^(rng.random((4,n))<.2)
    h,c=net.gru(history(s,y),grad=True)
    _,H=net.value(h)
    L=H@net.p['R']+net.p['t']
    a=np.where(rng.random(n)<.5,rng.integers(3,size=n),np.argmax(expit(L)-[.02,.02,0],1))
    u=np.where(a==2,0,np.where(m,a,s)^(rng.random(n)<.2))
    hv,c2=net.gru(extra(a,u),h,True)
    ll,T=net.value(hv)
    choose_reg=np.where(rng.random(n)<.25,rng.integers(2,size=n),np.argmax(ll,1))
    goal=rng.integers(2,size=n)
    response=np.where(choose_reg,np.where(m,goal,s)^(rng.random(n)<.2),goal^(rng.random(n)<.35))
    win=(response==goal).astype('float32')
    net.zero();idx=np.arange(n)
    d=np.zeros_like(ll);d[idx,choose_reg]=(expit(ll[idx,choose_reg])-win)/n
    dh=net.back(net.dvalue(hv,T,d),c2)
    e=np.zeros_like(L);e[idx,a]=(expit(L[idx,a])-win)/n
    net.g['R']+=H.T@e;net.g['t']+=e.sum(0)
    df=(e@net.p['R'].T)*(1-H*H)
    net.g['F']+=h.T@df;net.g['f']+=df.sum(0)
    net.back(dh+df@net.p['F'].T,c);net.step()
    return ((y.T@np.array([8,4,2,1]))+(s<<4)+(a<<5)+(u<<7)+(choose_reg<<8)+(goal<<9)+(win.astype(int)<<10)).astype('uint32')

def evaluate(net,seed,out):
    s=np.repeat([0,1],16);y=bits(np.tile(np.arange(16),2),4).T
    w=np.prod(np.where(y==s,.8,.2),axis=0)*.5
    h,_=net.gru(history(s,y))
    l=net.value(h)[1]@net.p['R']+net.p['t']
    pay=np.zeros((32,3))
    take=np.zeros((32,3,2))
    for j in range(3):
        a=np.full(len(s),j)
        for k in (0,1):
            u=np.full(len(s),k)
            v=net.value(net.gru(extra(a,u),h)[0])[0]
            use=(v[:,1]>v[:,0]).astype(float)
            take[:,j,k]=use
            for m in (0,1):
                prob=np.where((a if m else s)==k,.8,.2) if j!=2 else (1-k)
                pay[:,j]+=.5*prob*(.65+use*(.15 if m else -.15))
    assert np.allclose(pay[:,2],.65) and np.allclose(pay[np.arange(32),s],.65)
    np.savez_compressed(out/'states.npz',s=s,y=y,w=w,h=h,l=l,take=take,pay=pay)
    rows=[]
    for cost in [.02,.06]:
        a=(expit(l)-[cost,cost,0]).argmax(1)
        select=np.arange(len(s))
        acc=w@pay[select,a]
        net_score=acc-cost*(w@(a!=2))
        constant=w@pay-[cost,cost,0]
        rows.append(dict(seed=seed,cost=cost,switch=w@(a==1-s),repeat=w@(a==s),skip=w@(a==2),accuracy=acc,utility=net_score,vs_skip=net_score-.65,
              vs_constant=net_score-max(constant),fixed0=constant[0],fixed1=constant[1],forced_switch=w@pay[select,1-s]-cost,regular_on_match=w@take[select,1-s,1-s],regular_on_miss=w@take[select,1-s,s]))
    return rows

if __name__=='__main__':
    seed=PROBE[int(sys.argv[1])];out=Path(sys.argv[2] if len(sys.argv)>2 else 'artifacts')/f'probe_{seed}'
    out.mkdir(exist_ok=False,parents=True)
    net=init(seed);rng=np.random.default_rng(seed+11);t=time.monotonic()
    log=np.stack([train(net,rng) for i in range(STEPS)])
    assert all(np.isfinite(v).all() for v in net.p.values())
    np.save(out/'experience.npy',log);net.save(out/'active.npz')
    (out/'active.json').write_text(json.dumps(dict(task='probe',role='active',seed=seed,world=seed+11,steps=STEPS,batch=BATCH,seconds=time.monotonic()-t,status='complete'),indent=2))
    write(out/'eval.csv',evaluate(net,seed,out))
    (out/'done').write_text('complete\n')
