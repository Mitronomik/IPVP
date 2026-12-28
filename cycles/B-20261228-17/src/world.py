"""Deterministic environments and evaluation. No access to unchosen signals for any policy."""
from policy import *
import io,zipfile,json
CONTROLLERS=['continued','memory','no_age','periodic']
WORLDS=['restored','permanent','stable','empty','masked']
C=len(CONTROLLERS);M=len(WORLDS)
R=4;B=96;N=1024
def selected(path,keys):
    with zipfile.ZipFile(path) as z:
        return {k:np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False) for k in keys}
def parents(info):
    pref='final/'
    keys=['W','b','V','v']
    old='linked/forecast/2000/'
    p=selected(OLD/f"artifacts/fit_{info['prior']}.zip",[old+k for k in keys])
    s=selected(P/f"artifacts/fit_{info['parent']}.zip",['axes','sign']+
               [pref+x+'/'+k for x in ('selector','actor','decoder') for k in keys])
    def net(x):return {k:s[pref+x+'/'+k][0] for k in keys}
    return {k:p[old+k] for k in keys},net('selector'),net('actor'),net('decoder'),s['axes'],int(s['sign'])
def forward(w,x):
    return np.tanh(x@w['W']+w['b'])@w['V']+w['v']
def model(parent):
    old,sel,actor,decoder,axes,sign=parent
    raw=forward(actor,np.eye(2))
    settings=raw/np.linalg.norm(raw,axis=1,keepdims=True)
    return 3*np.sqrt(3)*sign*settings[:,axes].prod(1)
def case(g,r):
    rng=np.random.default_rng(g+100+r)
    start=int(rng.integers(96,161))
    end=start+int(rng.integers(210,351))
    useful=int(rng.integers(3,7))
    sign=2*rng.integers(2,size=4)-1
    return start,end,useful,sign
def generate(g,r,parent):
    start,end,target,sign=case(g,r)
    T=end+192
    rng=np.random.default_rng(g+200+r)
    x=rng.uniform(-2,2,(T,B))
    b=rng.integers(0,2,(T,B))
    d=b^(rng.random((T,B))<.10)
    base=(x+rng.normal(0,1.5,(T,B)))[:,:,None]+rng.normal(0,.20,(T,B,2))
    z=rng.integers(2,size=(T,4,B))
    znoise=rng.normal(0,.35,(T,4,B))
    inactive=(2*z-1)*sign[None,:,None]+znoise
    active=inactive.copy()
    active[:,target-3]=(2*b-1)*sign[target-3]+znoise[:,target-3]
    previous=expit(forward(parent[0],np.stack((x,x+1,-x,-x-1),axis=2)))
    def a_prob(obs):
        return expit(forward(parent[3],np.concatenate([x[:,:,None],obs],axis=2)))[:,:,0]
    off=a_prob(base);on=a_prob(base+b[:,:,None]*model(parent))
    return start,end,target,sign,x,b,d,previous,off,on,inactive,active
def exam(g,r,cut_weights,target,sign,parent):
    rng=np.random.default_rng(g+300+r)
    z=np.array([-1.,1.])*sign[target-3]+rng.normal(0,.35,(N,1))
    w=cut_weights[:,:,target-3]
    p=expit(w[:,:,None,None]*z[None,None])
    # B exam refers to a functional rig even in the never-useful control, a transfer diagnostic.
    x=rng.uniform(-2,2,(N,1))
    base=(x+rng.normal(0,1.5,(N,1)))+rng.normal(0,.20,(N,2))
    def a(b):
        return expit(forward(parent[3],np.column_stack([x,base+b*model(parent)]))).ravel()
    return dict(z=z,exam=p,exam_a=np.column_stack([a(0),a(1)]))
def trial(g,r,parent,policy):
    start,end,target,sign,x,b,d,previous,off,on,inactive,active=generate(g,r,parent)
    T=len(x)
    prior=forward(parent[1],np.eye(3)).ravel()
    assert prior.argmin()==2
    continued=Continued(parent[1],np.random.default_rng(g+400+r),M)
    pre=np.broadcast_to(np.r_[prior,.25,.25,.25,.25],(C-1,M,K)).copy()
    pre[:,:,1]=.25
    history=History(pre,np.broadcast_to(PRICES,pre.shape),np.broadcast_to(np.arange(K)<3,pre.shape))
    weights=np.zeros((C,M,4))
    out=dict(action=np.empty((T,C,M),'u1'),loss=np.empty((T,C,M)),seen=np.empty((T,C,M)),
             truth_loss=np.empty((T,C,M)),w_path=np.empty((T,C,M),'f'),
             events=(b+2*(b^d)).astype('u1'))
    snap={}
    signals=hashlib.sha256();access=hashlib.sha256()
    digest(signals,x,b,d,previous,off,on,inactive,active)
    i,j=np.indices((C,M))
    for t in range(T):
        if t in (0,start,end):
            snap[f'{t}/B']=weights.copy()
            for k,v in continued.par.items():snap[f'{t}/selector/'+k]=v.copy()
        if t==end:cut_weights=weights.copy()
        score=continued.values()
        features=history.features()
        features[1,:,:,3]=0.
        pred=mlp(features[:2],np.broadcast_to(policy,(2,DIM)))
        action=np.zeros((C,M),int)
        action[0]=score.argmin(1)
        action[1:3]=pred.argmin(2)
        action[3]=history.smooth[2].argmin(1) if t%16 else 2+(t//16)%5
        # The environment is read only after the choice has been made.
        good=np.array([t<start or t>=end,t<start,True,t<start,t<start or t>=end])
        available=np.where(good[:,None],on[t],off[t])
        chosen=(action-3).clip(0,3)
        use=action>=3
        values=np.where((j==3)[:,:,None],inactive[t][chosen],active[t][chosen])*use[:,:,None]
        raw=weights[i,j,chosen][:,:,None]*values
        bp=expit(raw)
        p=np.where((action==0)[:,:,None],previous[t],np.where((action==2)[:,:,None],available,bp))
        paid=((p-d[t])**2).mean(2)+PRICES[action]
        seen=paid.copy()
        if t>=end:
            seen[:,4]=np.where(action[:,4]==2,((off[t]-d[t])**2).mean()+PRICES[2],paid[:,4])
        gradient=((bp-d[t])*values).mean(2)
        weights[i,j,chosen]-=3.5*gradient
        out['w_path'][t]=np.where(use,weights[i,j,chosen],0.)
        continued.feed(action[0],seen[0],score)
        history.feed(action[1:],seen[1:])
        digest(access,action,values,d[t],p,seen)
        out['action'][t]=action;out['seen'][t]=seen;out['loss'][t]=paid
        out['truth_loss'][t]=((p-b[t])**2).mean(2)
    for k,v in continued.par.items():snap['final/selector/'+k]=v.copy()
    snap['final/B']=weights;snap['offset']=continued.offset
    for name in ['loss','action','seen','truth_loss','w_path']:
        u=out[name]
        for k in [1,4]:assert np.array_equal(u[:end,:,0],u[:end,:,k]),name
        assert np.array_equal(u[:start,:,0],u[:start,:,2]),name
    assert np.array_equal(out['action'][:,:,1],out['action'][:,:,4])
    assert np.array_equal(out['seen'][:,:,1],out['seen'][:,:,4])
    assert np.array_equal(out['seen'][:,:,:4],out['loss'][:,:,:4])
    meta=dict(start=start,end=end,target=target,polarity=sign.tolist(),stream=signals.hexdigest(),visible=access.hexdigest())
    return meta,{**snap,**out,**exam(g,r,cut_weights,target,sign,parent)}
