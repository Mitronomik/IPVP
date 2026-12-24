"""A fresh paired test of a learned expected payoff for probing."""
from diagnostic import *
def fresh(i):
    assert i in range(21)
    return 14400000+101*i if i<5 else 14500000+101*(i-5)
s.seed=e.seed=report.seed=fresh
s.moments=delta

def utility(i,replay=None):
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
        else:
            run=(coins[:,0]>=.5).astype(int)
            which=score.argmax(1)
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
            strategy[step,0]=value_gradient(gate,data,run,r);gate.step()
        if step in (0,699,1399):
            snapshots.append(np.column_stack([cache1[1],hidden.reshape(B,-1)*run[:,None]]))
        if step in (699,1399):
            for name,obj in zip(('gate','local'),team):obj.snapshot(out,name+'/'+str(step+1))
    out['unpriced_v']=out['gate/1400/v'].copy()
    out['gate/1400/v'][1]-=.020
    out.update(actions=record,gain=gain,cost=costs,objective=strategy,hidden=np.stack(snapshots))
    return out,dh.hexdigest(),ds.hexdigest()

def do_pair(i,op,name):
    assert name in ['control-both','value-both']
    control=name=='control-both'
    if op=='report':
        report.make(i,Path(sys.argv[4]) if len(sys.argv)>4 else Path(name)/'results',Path(name),read)
        return
    g=fresh(int(i));i=int(i)
    a=Path(name)/f'artifacts/fit_{g}.zip';b=a.with_name(f'test_{g}.zip')
    assert op in ('fit','verify')
    if op=='fit':assert not a.exists() and not b.exists()
    w,stream,views=(staged if control else utility)(i,read(a)[0]['actions'] if op=='verify' else None)
    if not control:
        u0,m0=read(Path('control-both/artifacts')/a.name)
        assert stream==m0['random_sha256']
        for k,r in u0.items():
            if k.startswith('local/') or '/0/' in k or '/700/' in k or k in ('calibration','coef'):
                assert np.array_equal(w[k],r),k
        for k in ('gain','cost','actions','objective'):assert np.array_equal(w[k][:700],u0[k][:700])
    if op=='fit':dump(a,dict(seed=g,batch=B,steps=STEPS,calibration=g+7,train=g+11,random_sha256=stream,
                 visible_sha256=views,eps=EPS if control else 0.,hidden_at=[1,700,1400],condition=name),w)
    u,m=read(a);same(w,u);assert stream==m['random_sha256'] and views==m['visible_sha256']
    d=e.evaluate(i,u)
    if not control:
        unpacked=e.evaluate(i,dict(u,**{'gate/1400/v':u['unpriced_v']}))
        for c in CASES:
            assert np.array_equal(unpacked[c+'/forced'],d[c+'/forced'])
            for k in ['run','q','mse','worked','random_mse']:
                d[c+'/unpriced_'+k]=unpacked[c+'/'+k]
        alt=[metrics(i,unpacked,c) for c in CASES]
        d['unpriced_joint']=np.array(criteria(alt)['joint'])
    if op=='fit':dump(b,dict(seed=g,world=g+21,n=N,history=L,fresh=F,cases=CASES,condition=name),d)
    same(d,read(b)[0])
    print(i,g,name,op,'exact array match, T swap, invisible-label and short-route checks OK',flush=True)
if __name__=='__main__':do_pair(*sys.argv[1:4])
