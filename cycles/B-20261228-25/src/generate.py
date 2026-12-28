"""25G. Black-box learning of a shared stimulus network and a response decoder."""
import sys,hashlib
import numpy as np
from apparatus25 import N,CODES,random_test,start,edit,predict,target
from learner import Adam,GRID,COST,EDIT,learn,output,read,save,same
from cohort import ROOT,POOL
from study import pref

def programs(p):
    return .5*np.tanh(p[...,:40].reshape(p.shape[:-1]+(8,5))),p[...,40:].reshape(p.shape[:-1]+(8,5))

def trial_loss(theta,offset,noise):
    # The simulator returns only the performance of this candidate, on new inputs.
    code,decoder=programs(theta)
    obs=(code@offset[...,None])[...,0]+noise
    correction=(obs[...,None,:]@decoder)[...,0,:]
    remaining=offset+correction
    remaining[...,4]=np.clip(remaining[...,4],-.5,.5)
    future=(remaining@(.5*CODES[:,:5].T))
    return (4.*(future**2).mean(-1)).astype('f4')

def search(seed):
    rng=np.random.default_rng(seed+301)
    e=rng.normal(.0,.44,(8,1))+rng.normal(0,.006,(8,5))
    init=np.r_[e.ravel(),rng.normal(0,.08,40)]
    pars={'p':np.tile(init,(2,1))}
    opt=Adam()
    epochs=600
    batch=64
    fault=rng.integers(5,size=(epochs,batch),dtype='i1')
    amp=rng.choice(np.array([-36,-28,-20,20,28,36],'i1'),size=(epochs,batch))
    noise=rng.integers(-3,4,(epochs,batch,8),dtype='i1')
    perturb=np.random.default_rng(seed+302)
    log=[]
    trajectory=[pars['p'].copy()]
    for t in range(epochs):
        z=perturb.normal(size=(batch,80))
        vec=np.broadcast_to(z,(2,batch,80)).copy()
        vec[1,:,:40]=0.
        sigma=.07 if t<360 else .022
        candidates=pars['p'][:,None,None,:]+sigma*vec[:,None,:,:]*np.array([1.,-1.])[None,:,None,None]
        displacement=(fault[t,:,None]==np.arange(5))*amp[t,:,None]/100.
        score=trial_loss(candidates,displacement,noise[t]/100.)
        log.append(score)
        grad=(((score[:,0]-score[:,1])/(2*sigma))[:,:,None]*vec).mean(1)
        opt.step(pars,dict(p=grad),.035 if t<360 else (.012 if t<530 else .003))
        trajectory.append(pars['p'].copy())
    return dict(search_fault=fault,search_amp=amp,search_noise=noise,loss=np.array(log),
                trace=np.array(trajectory),theta=pars['p'].copy())

def update(response,decoder):
    p=response@decoder
    loc=np.abs(p).argmax(1)
    amount=p[np.arange(len(loc)),loc]
    step=GRID[np.abs(GRID[None,:]-amount[:,None]).argmin(1)]
    ok=amount**2>EDIT
    return np.where(ok,loc,5).astype('i1'),np.where(ok,step,0.)

def features(history,trace):
    return np.concatenate([history/.30,trace/.2],axis=-1)

def train_check(seed,theta):
    n=24576
    rng=np.random.default_rng(seed+311)
    f=rng.integers(7,size=n,dtype='i1')
    amp=rng.choice(np.array([-36,-28,-20,20,28,36],'i1'),n)
    echo=rng.integers(2,size=n,dtype='i1').astype(bool)
    err=rng.integers(-3,4,(n,8),dtype='i1')
    history=rng.integers(-3,4,(n,6),dtype='i1')+amp[:,None]*(f!=6)[:,None]
    trace=(20*(2*rng.integers(2,size=(n,4),dtype='i1')-1)*echo[:,None]
           +rng.integers(-2,3,(n,4),dtype='i1'))
    code,decoder=programs(theta)
    before=(f[:,None]==np.arange(5))*amp[:,None]/100.
    report=(before@code.T)*(~echo[:,None])+err/100.
    loc,step=update(report,decoder)
    after=before+(loc[:,None]==np.arange(5))*step[:,None]
    after[:,4]=after[:,4].clip(-.5,.5)
    future=.5*CODES[:,:5].T
    gain=4.*(((before@future)**2).mean(1)-((after@future)**2).mean(1))-EDIT*(loc!=5)
    model,log=learn(seed+312,features(history/100.,trace/100.),gain,1700)
    return model,dict(f=f,amp=amp,echo=echo,err=err,history=history,trace=trace,
                      loc=loc,step=np.rint(step*100).astype('i1'),gain=gain,log=log)

def exam(seed,base,theta,model):
    d=random_test(seed+321)
    del d['code']  # Neither the catalogue nor the independence summaries of 25 are used.
    f,key,orig,pre,world,meter,alarm=start(base,d)
    n=len(f)
    row=np.arange(n)
    ix=row//7
    role=d['kind'][ix]
    trace=d['cal'][ix].copy()
    # In 25G only one path is independent. Reuse 25's calibration for the old
    # echo paths, replace the other two formerly independent calibration traces.
    rng=np.random.default_rng(seed+322)
    alt=20*(2*rng.integers(2,size=(N,6,4),dtype='i1')-1)
    d['cal']=d['cal']+alt*np.isin(d['kind'],[2,3])[:,:,None]
    trace=d['cal'][ix]
    real=np.where(f==6,0,d['amp'][ix])
    history=real[:,None]+d['alarm_noise'][ix]
    def decide(h,trace):
        v=features(np.broadcast_to(h[:,None,:]/100.,(n,6,6)),trace/100.)
        q=output(model,v)/10.-COST
        return np.c_[q,np.zeros(n)].argmax(1).astype('i1'),q
    a,q=decide(history,trace)
    d.update(base=base,pre=pre,fault=f,alarm=alarm,values=q,history=history)
    forced=(role==0).argmax(1).astype('i1')
    shuffled=trace.copy()
    other=(role==1).argmax(1)
    shuffled[row,forced]=trace[row,other]
    shuffled[row,other]=trace[row,forced]
    def run(name,r,which=0,lost=False,weak=False):
        code,decoder=programs(theta[which])
        x=np.broadcast_to(code,(n,8,5))
        initial=orig+.5*(pre-orig) if weak else pre
        difference=predict(initial,x,key,meter)-target(orig,x,key,world)
        idx=r.clip(max=5)
        signal=(role[row,idx]==0)&(r!=6)&(not lost)
        response=difference.round(10)*signal[:,None]+d['err'][ix,idx]/100.
        loc,step=update(response,decoder)
        loc[r==6]=5
        step[r==6]=0.
        if name=='active':
            d['active_report']=np.where((r!=6)[:,None],response,0.)
        d[name+'_route']=r.astype('i1')
        d[name+'_loc']=loc
        d[name+'_step']=step
        d[name+'_state']=edit(initial,key,loc,step)
    run('active',a)
    run('forced',forced)
    run('frozen',forced,1)
    run('random',d['uniform'][ix])
    run('swapped',decide(history,shuffled)[0])
    run('lost',a,lost=True)
    run('hidden',decide(d['alarm_noise'][ix],trace)[0])
    weak=np.isin(f,[2,3,4])
    weak_hist=history-np.where(weak,real*.5,0.)[:,None]
    run('weak',decide(weak_hist,trace)[0],weak=True)
    return d

def run(i,op):
    assert i in range(len(POOL)) and op in ['fit','verify']
    meta=POOL[i].copy()
    seed=meta['seed']
    path=ROOT/f'artifacts/learned_{seed}.zip'
    if op=='fit':
        assert not path.exists()
    parent=ROOT/f'artifacts/trial_{seed}.zip'
    base=read(parent)[1]['base']
    d=search(seed)
    m,log=train_check(seed,d['theta'][0])
    sha=hashlib.sha256(d['theta'].tobytes())
    for _,v in sorted(m.items()):
        sha.update(v.tobytes())
    meta.update(weights=sha.hexdigest(),parent_sha=hashlib.sha256(parent.read_bytes()).hexdigest(),schema=2)
    d.update(pref('train',log))
    d.update(pref('auditor',m))
    d.update(exam(seed,base,d['theta'],m))
    if op=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert meta==saved
    same(d,arrays)
    print(i,seed,op,'OK',meta['weights'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
