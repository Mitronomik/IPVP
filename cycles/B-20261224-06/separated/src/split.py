"""One policy with visibility-only purchase scores and a sign-sensitive recurrent forecast."""
from pathlib import Path
import sys,copy,time
import numpy as np
from scipy.special import softmax
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'src'))
import beacons as base
from beacons import N,COST,ROLES,POINTS,SHIFT,worlds,reply,outcome,pack,unpack,act,center,save

def make(seed,dtype='float32'):
    m=base.make(seed,dtype)
    rng=np.random.default_rng(seed+3)
    extra={'A':rng.normal(0,.35,(3,16)),'a':np.zeros(16),'B':rng.normal(0,.025,(16,3)),'b2':np.zeros(3)}
    for k,v in extra.items():
        m.p[k]=v.astype(dtype)
        m.m[k]=np.zeros_like(m.p[k]);m.s[k]=np.zeros_like(m.p[k])
    return m

def decode(w,r,j):
    bits,paid,rate,x=base.decode(w,'switch' if r=='neutral' else r,j)
    if r=='neutral':
        assert j>1200
        rate[:]=0
    return bits,paid,rate,x

def policy(m,x):
    seen=x.copy()
    seen[:,:2]=2*np.abs(x[:,:2])-1
    inp=np.concatenate([seen,seen[:,[1,0,2]]])
    hidden=np.tanh(inp@m.p['A']+m.p['a'])
    l,r=np.split(hidden@m.p['B']+m.p['b2'],2)
    avg=(l+r)*.5
    return np.stack((avg[:,0],l[:,1],r[:,1],avg[:,2]),1),inp,hidden

def initial(x):
    obs=x.copy()
    obs[:,2]=0
    return obs

def batch(net,x,paid,rate,env=None,tape=None,adv=None):
    assert (env is None)!=(tape is None)
    n=len(paid);idx=np.arange(n);dt=net.dtype
    x=x.astype(dt)
    logits,inp,H=policy(net,x)
    if env is None:a,val,ans,gross=unpack(tape)
    else:
        truth,u=env
        a=act(logits,u[0])
        val=(2*truth[idx,a-1]-1)*(a>0)
    y=reply(a,val).astype(dt)
    end,cache=net.gru(np.stack([initial(x),y,np.zeros_like(x)]),grad=True)
    l1,f1=net.value(end)
    if env is not None:
        ans=np.stack([act(l1[:,j:j+2],z) for j,z in zip((4,6),u[1:])],1)
        gross=outcome(truth,ans,paid)
        tape=pack(a,val,ans,gross)
    netpay=gross-rate*(a>0)
    if adv is None:adv=(center(netpay,paid).astype(dt),center(gross,paid).astype(dt))
    d0=np.zeros_like(logits);d1=np.zeros_like(l1);loss=0.
    for l,grad,c,b in ((logits,d0,a,adv[0]),(l1[:,4:6],d1[:,4:6],ans[:,0],adv[1]),
                        (l1[:,6:],d1[:,6:],ans[:,1],adv[1])):
        prob=softmax(l,axis=1)
        loss-=np.mean(np.log(prob[idx,c])*b)
        prob[idx,c]-=1
        grad[:]=prob*(b/n)[:,None]
    net.zero()
    g=net.dvalue(end,f1,d1)
    for cell in reversed(cache):g=net.backward_cell(g,[cell])
    d=np.concatenate([d0[:,[0,k,3]] for k in (1,2)])
    d[:,[0,2]]*=.5
    net.g['B']=H.T@d;net.g['b2']=d.sum(0)
    dh=(d@net.p['B'].T)*(1-H*H)
    net.g['A']=inp.T@dh;net.g['a']=dh.sum(0)
    return tape,loss,adv

def run(i,dest):
    assert 0<=i<16
    seed=6200000+101*i
    path=dest/f'split_{seed}.zip'
    if path.exists():raise FileExistsError(path)
    rng=np.random.default_rng(seed+11)
    start=time.monotonic()
    nets={r:make(seed) for r in ROLES}
    data={'world':np.empty((1800,N),'uint8'),'neutral/log':np.empty((600,N),'uint8')}
    for r,net in nets.items():
        base.snapshot(data,net,r,0)
        data[r+'/log']=np.empty((1800 if r=='switch' else 1200,N),'uint8')
    for j in range(1,1801):
        if j==1201:
            nets['neutral']=copy.deepcopy(nets['switch'])
            for attr in ('m','s'):
                for k,v in getattr(nets['switch'],attr).items():data['fork/'+attr+'/'+k]=v.copy()
        w,u=worlds(rng)
        data['world'][j-1]=w
        for r,net in nets.items():
            if j>1200 and r not in ('switch','neutral'):continue
            bits,paid,rate,x=decode(w,r,j)
            v,loss,_=batch(net,x,paid,rate,env=(bits,u))
            assert np.isfinite(loss)
            data[r+'/log'][j-1-(1200 if r=='neutral' else 0)]=v
            net.step()
            if j in POINTS+SHIFT:base.snapshot(data,net,r,j)
    save(path,dict(seed=seed,index=i,readout_seed=seed+2,action_seed=seed+3,env_seed=seed+11,steps=POINTS,
        shift=SHIFT,roles=ROLES+('neutral',),batch=N,fee=COST,seconds=time.monotonic()-start,status='complete'),data)
    print(path.name,'complete',round(time.monotonic()-start,2),flush=True)

if __name__=='__main__':run(int(sys.argv[1]),Path(sys.argv[2]))
