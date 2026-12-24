"""One optional purchase, a delayed two-bit forecast, no auxiliary losses."""
from pathlib import Path
import numpy as np
from scipy.special import softmax
import sys,time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'B-20261224-05'/'src'))
from learn import Net,act,save
N=128
COST=.04
ROLES=('mixed','cold','ledger','switch')
POINTS=(0,100,400,900,1200)
SHIFT=(1201,1210,1250,1300,1500,1800)

def make(seed,dtype='float32'):
    net=Net(seed,dtype)
    net.p['V']=np.random.default_rng(seed+2).normal(0,(2/24)**.5,(16,8)).astype(dtype)
    net.p['v']=np.zeros(8,dtype)
    for k in ('V','v'):
        net.m[k]=np.zeros_like(net.p[k]);net.s[k]=np.zeros_like(net.p[k])
    return net

def worlds(rng):
    # Bits 0-2 are L,R and the nuisance. Bits 3-4 are 1,2 hidden or 0 both shown.
    hide=rng.choice([1,2,0],N,p=[.375,.375,.25])
    open_=rng.permutation(N)<N//2
    w=rng.integers(8,size=N)+8*hide+32*open_
    return w.astype('uint8'),rng.random((3,N))

def decode(w,role,step):
    hidden=(w>>3)&3
    truth=(w[:,None]>>np.arange(3))&1
    paid=(w>>5).astype(bool)
    if role=='cold':paid[:]=False
    if role=='switch':paid[:]=step<=1200
    cue=np.ones(len(w),int) if role=='switch' else 2*paid.astype(int)-1
    rate=np.where((role=='ledger')&~paid,0.,COST)
    x=np.stack([np.where(hidden==s+1,0,2*truth[:,s]-1) for s in (0,1)]+[cue],1)
    return truth,paid,rate,x

def reply(a,val):
    return (a[:,None]==np.arange(1,4))*val[:,None]

def outcome(truth,answers,paid):
    return np.where(paid,(answers==truth[:,:2]).mean(1),.75)

def pack(a,val,answers,gross):
    # Upper two bits encode correct count, 3 denotes a locked gross payment.
    score=np.where(gross==.75,3,gross*2).astype(int)
    return (a+4*(val>0)+8*answers[:,0]+16*answers[:,1]+32*score).astype('uint8')

def unpack(v):
    a=v&3
    val=(2*((v.astype(int)>>2)&1)-1)*(a>0)
    answers=(v[:,None]>>np.array([3,4]))&1
    gross=np.where(v>>5==3,.75,(v>>5)*.5)
    return a,val,answers,gross

def center(y,paid):
    y=y.astype('float64')
    out=np.zeros_like(y)
    for mask in (paid,~paid):
        k=mask.sum()
        if k>1:out[mask]=y[mask]-(y[mask].sum()-y[mask])/(k-1)
    return out

def batch(net,x,paid,rate,env=None,tape=None,adv=None):
    """x contains only the initial visible values and cue. Replay omits all hidden bits."""
    assert (env is None)!=(tape is None)
    n=len(paid);idx=np.arange(n);dt=net.dtype
    x=x.astype(dt)
    before,c0=net.gru(x[None],grad=True)
    l0,f0=net.value(before)
    if env is None:a,val,ans,gross=unpack(tape)
    else:
        truth,u=env
        a=act(l0[:,:4],u[0])
        val=(2*truth[idx,a-1]-1)*(a>0)
    ans_in=reply(a,val).astype(dt)
    end,c1=net.gru(np.stack([ans_in,np.zeros_like(x)]),before,True)
    l1,f1=net.value(end)
    if env is not None:
        ans=np.stack([act(l1[:,j:j+2],z) for j,z in zip((4,6),u[1:])],1)
        gross=outcome(truth,ans,paid)
        tape=pack(a,val,ans,gross)
    netpay=gross-rate*(a>0)
    if adv is None:adv=(center(netpay,paid).astype(dt),center(gross,paid).astype(dt))
    d0=np.zeros_like(l0);d1=np.zeros_like(l1);loss=0.
    for logit,grad,choice,benefit in ((l0[:,:4],d0[:,:4],a,adv[0]),
          (l1[:,4:6],d1[:,4:6],ans[:,0],adv[1]),(l1[:,6:],d1[:,6:],ans[:,1],adv[1])):
        prob=softmax(logit,axis=1)
        loss-=np.mean(np.log(prob[idx,choice])*benefit)
        prob[idx,choice]-=1
        grad[:]=prob*(benefit/n)[:,None]
    net.zero()
    g=net.dvalue(end,f1,d1)
    for cache in reversed(c1):g=net.backward_cell(g,[cache])
    net.backward_cell(g+net.dvalue(before,f0,d0),c0)
    return tape,loss,adv

def snapshot(data,net,role,j):
    for k,v in net.p.items():
        assert np.isfinite(v).all()
        data[f'{role}/{j}/{k}']=v.copy()

def run(i,dest):
    assert 0<=i<16
    seed=6100000+101*i
    path=dest/f'beacons_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    rng=np.random.default_rng(seed+11)
    start=time.monotonic()
    nets={r:make(seed) for r in ROLES}
    data={'world':np.empty((1800,N),'uint8')}
    for r,net in nets.items():
        snapshot(data,net,r,0)
        data[r+'/log']=np.empty((1800 if r=='switch' else 1200,N),'uint8')
    for j in range(1,1801):
        w,u=worlds(rng)
        data['world'][j-1]=w
        for r,net in nets.items():
            if j>1200 and r!='switch':continue
            bits,paid,rate,x=decode(w,r,j)
            v,loss,_=batch(net,x,paid,rate,env=(bits,u))
            assert np.isfinite(loss)
            data[r+'/log'][j-1]=v
            net.step()
            if j in POINTS+SHIFT:snapshot(data,net,r,j)
    save(path,dict(seed=seed,index=i,readout_seed=seed+2,env_seed=seed+11,steps=POINTS,
        shift=SHIFT,roles=ROLES,batch=N,fee=COST,seconds=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
