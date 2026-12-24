"""Paired interventions. Inherit the locked world, policy, budget and evaluation."""
import stand as s
import evaluate as e
import report
from evaluate import *
original=s.moments
def delta(x,z,t,trial):return original(.5*(x+z)-t,.5*(x-z),t,trial-z[:,None,:])
def value_gradient(obj,x,act,target):
    y,h=obj.forward(x)
    at=(np.arange(len(y)),act)
    err=y[at]-target
    dy=np.zeros_like(y);dy[at]=err/len(y)
    dh=(dy@obj.p['V'].T)*(1-h*h)
    obj.g=dict(V=h.T@dy,v=dy.sum(0),W=x.T@dh,b=dh.sum(0))
    return float((err**2).mean()*.5)
def staged(i,replay=None):
    g=s.seed(i);rng=np.random.default_rng(g+11)
    team=start(g);gate,local=team
    calibration,coef=calibrate(g)
    out=dict(coef=coef,calibration=calibration)
    for name,obj in zip(('gate','local'),team):obj.snapshot(out,name+'/0')
    record=np.empty((STEPS,B),'uint16')
    gain=np.empty((STEPS,B),'float32')
    costs=np.empty((STEPS,B),'float32')
    strategy=np.zeros((STEPS,2))
    snapshots=[]
    dh=hashlib.sha256();ds=hashlib.sha256()
    for step in range(STEPS):
        order,gains,idx,j,b,hist,fut,coins=trial_batch(rng)
        digest(dh,order,gains,j,b,hist,fut,coins)
        h=signals(hist,j,b,gains,idx)
        data,desc=inputs(h);x=desc.reshape(-1,10)
        run,cache1=gate.policy(data,coins[:,0])
        score,hidden=local.forward(x)
        if step<700:
            run=np.ones(B,dtype=int)
            which=(3*coins[:,1:].ravel()).astype(int)
        else:which=score.argmax(1)
        selected=(which.reshape(B,2)-1)*run[:,None]
        q=np.zeros((B,D),'int8');q[np.arange(B)[:,None],idx]=selected
        assert (np.count_nonzero(q,axis=1)<=2).all() and not q[run==0].any()
        code=(idx[:,0]+8*idx[:,1]+64*run+128*(1+selected[:,0])+512*(1+selected[:,1])).astype('uint16')
        if replay is not None:assert np.array_equal(replay[step],code)
        record[step]=code
        new=signals(fut,j,b,gains,None)
        prediction=coef[0]*new['x']+coef[1]*reading(new,q)
        previous=coef[0]*new['x']+coef[1]*new['z']
        target=new['t']
        cost=(.005*2*run+.01*np.count_nonzero(q,axis=1)).astype('float32')
        r=((previous-target)**2-(prediction-target)**2).mean(1)-cost
        gain[step]=r;costs[step]=cost
        digest(ds,data,desc*run[:,None,None],prediction,previous,target)
        if step<700:
            strategy[step,1]=value_gradient(local,x,which,np.repeat(r,2));local.step()
        else:
            strategy[step,0]=gate.gradient(cache1,run,r,B);gate.step()
        if step in (0,699,1399):
            snapshots.append(np.column_stack([cache1[1],hidden.reshape(B,-1)*run[:,None]]))
        if step in (699,1399):
            for name,obj in zip(('gate','local'),team):obj.snapshot(out,name+'/'+str(step+1))
    out.update(actions=record,gain=gain,cost=costs,objective=strategy,hidden=np.stack(snapshots))
    return out,dh.hexdigest(),ds.hexdigest()

def checksum(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def unpack(path):
    d,m=read(path)
    if 'shared' in m:
        base=ROOT/'artifacts'/path.name
        assert checksum(base)==m['shared']
        old,_=read(base)
        assert d.keys()<=old.keys()
        return {**old,**d},m
    return d,m
def configure(name):
    kind=name.split('-')[-1]
    assert kind in ('contrast','practice','both')
    s.moments=delta if kind!='practice' else original
    if name.startswith('fresh-'):
        def extra(i):
            assert 5<=i<=20
            return 14300000+101*(i-5)
        s.seed=e.seed=report.seed=extra
    return train if kind=='contrast' else staged
def do(i,op,name):
    trainer=configure(name)
    paired=not name.startswith('fresh-')
    if op=='report':
        report.make(i,Path(sys.argv[4]) if len(sys.argv)>4 else Path(name)/'results',Path(name),unpack)
        return
    g=s.seed(int(i));i=int(i)
    a=Path(name)/f'artifacts/fit_{g}.zip';b=a.with_name(f'test_{g}.zip')
    assert op in ('fit','verify')
    if op=='fit':assert not a.exists() and not b.exists()
    w,stream,views=trainer(i,read(a)[0]['actions'] if op=='verify' else None)
    if paired:
        v,m=read(ROOT/'artifacts'/a.name)
        assert stream==m['random_sha256']
        for k,r in v.items():
            if '/0/' in k or k in ('calibration','coef'):assert np.array_equal(w[k],r)
    if op=='fit':dump(a,dict(seed=g,batch=B,steps=STEPS,calibration=g+7,train=g+11,random_sha256=stream,
                 visible_sha256=views,eps=EPS,hidden_at=[1,700,1400],condition=name),w)
    u,m=read(a);same(w,u);assert stream==m['random_sha256'] and views==m['visible_sha256']
    d=e.evaluate(i,u)
    if op=='fit':
        meta=dict(seed=g,world=g+21,n=N,history=L,fresh=F,cases=CASES,condition=name)
        save_data=d
        if paired:
            base=ROOT/'artifacts'/b.name;old,_=read(base)
            assert old.keys()==d.keys()
            assert np.array_equal(old['streams_sha256'],d['streams_sha256'])
            meta['shared']=checksum(base)
            save_data={k:v for k,v in d.items() if old[k].dtype!=v.dtype or old[k].shape!=v.shape or old[k].tobytes()!=v.tobytes()}
        dump(b,meta,save_data)
    same(d,unpack(b)[0])
    print(i,g,name,op,'exact array match, T swap, invisible-label and short-route checks OK',flush=True)
if __name__=='__main__':do(*sys.argv[1:4])
