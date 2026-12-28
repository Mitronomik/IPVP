"""24R. Fresh random streams. Only pre-existing forecasts reach the new layer."""
import sys,hashlib
import numpy as np
from cohort import POOL,ROOT
from study import prefix,group,history
from learner import Adam,read,save,same,guess,forecasts,representation,values,decide,record,revise
from world import blocks,signals

def sub(d,label):
    return {k[len(label)+1:]:v for k,v in d.items() if k.startswith(label+'_')}

def fit(seed,q,action,gross):
    rng=np.random.default_rng(seed)
    m=dict(w=rng.normal(0,.52,(3,16)),b=rng.normal(0,.35,16),
           v=rng.normal(0,.22,(16,3)),a=np.zeros(3))
    opt=Adam()
    trace=[]
    for j in range(1200):
        k=rng.integers(len(q),size=128)
        h=np.tanh(q[k]@m['w']+m['b'])
        pred=h@m['v']+m['a']
        idx=(np.arange(len(k)),action[k])
        diff=pred[idx]-gross[k]
        trace.append((diff*diff).mean())
        delta=np.zeros_like(pred)
        delta[idx]=diff/len(k)
        back=(delta@m['v'].T)*(1-h*h)
        opt.step(m,dict(w=q[k].T@back,b=back.sum(0),v=h.T@delta,a=delta.sum(0)),
                 .012 if j<950 else .001)
    return m,np.array(trace)

def calibration(seed,w,m):
    d=blocks(seed+401,8192,32,False,1)
    rng=np.random.default_rng(seed+402)
    mode=rng.integers(4,size=8192,dtype='i1')
    act=rng.integers(3,size=8192,dtype='i1')
    bias,rec,(z,a,b,y,coin)=history(w,d,mode,32)
    q=values(m,representation(m,rec))
    selected=guess(forecasts(w,bias,z,a,b),coin)[np.arange(len(mode)),0,act]
    gross=np.where(selected==y[:,0],1,-1).astype('i1')
    model,log=fit(seed+403,q,act,gross)
    return model,dict(**d,mode=mode,action=act,gross=gross,predictions=q,loss=log)

def assess(seed,w,m,cal):
    panel=blocks(seed+411,256,192,True,8)
    d,mode=group(panel)
    z,a,b,y,coin=signals(d,mode)
    rng=np.random.default_rng(seed+412)
    noise=rng.random(y[::4].shape)<.35
    weak=y[::4]^noise
    z,a,b,y,coin=[np.concatenate([x,x[::4]]) if j!=3 else np.concatenate([x,weak])
                  for j,x in enumerate((z,a,b,y,coin))]
    bias=revise(w,z[:,:16],y[:,:16])
    allpred=forecasts(w,bias,z[:,16:],a[:,16:],b[:,16:])
    decisions=guess(allpred,coin[:,16:])
    obs=record(allpred[:,:192],y[:,16:208])
    out=dict(**prefix('panel',panel),noise=noise,bias=bias,mode=np.r_[mode,np.full(256,4,'i1')],
             answer=decisions[:,192:],truth=y[:,208:])
    for n in [48,192]:
        q=values(m,representation(m,obs[:,:n]))
        simple=np.where(decisions[:,:n]==y[:,16:16+n,None],1.,-1.).mean(1)
        for tag,outcome in [('original',q),('adjusted',values(cal,q)),('empirical',simple)]:
            out[f'{tag}_{n}_q']=outcome
            out[f'{tag}_{n}_action']=decide(outcome)
    return out

def run(i,op):
    assert i in range(len(POOL)) and op in ['fit','verify']
    meta=POOL[i].copy()
    seed=meta['seed']
    path=ROOT/f'artifacts/adjust_{seed}.zip'
    if op=='fit':
        assert not path.exists()
    parent=ROOT/f'artifacts/run_{seed}.zip'
    source,d=read(parent)
    w,m=d['base_w'],sub(d,'model')
    cal,log=calibration(seed,w,m)
    sha=hashlib.sha256()
    for _,v in sorted(cal.items()):
        sha.update(v.tobytes())
    meta.update(weights=sha.hexdigest(),schema=2,source=hashlib.sha256(parent.read_bytes()).hexdigest())
    out=dict(**prefix('training',log),**prefix('cal',cal))
    out.update(assess(seed,w,m,cal))
    if op=='fit':
        save(path,meta,out)
    saved,arrays=read(path)
    assert meta==saved
    same(out,arrays)
    print(i,seed,op,'OK',meta['weights'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
