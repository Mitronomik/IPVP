"""Learn on one observed return per episode. Freeze, calibrate, then evaluate."""
import sys,hashlib
import numpy as np
from cohort import ROOT,POOL
from learner import base_model,revise,forecasts,record,guess,representation,values,decide,train,read,save,same
from world import blocks,signals

def prefix(name,items):
    return {name+'_'+k:v for k,v in items.items()}

def group(d):
    return {k:np.repeat(v,4,0) for k,v in d.items()},np.tile(np.arange(4,dtype='i1'),len(d['law']))

def history(w,d,mode,n,internal=False,invert=False):
    z,a,b,y,coin=signals(d,mode,internal)
    bias=revise(w,z[:,:16],y[:,:16])
    sl=slice(16,16+n)
    old=forecasts(w,bias,z[:,sl],a[:,sl],b[:,sl],invert)
    return bias,record(old,y[:,sl]),(z[:,16+n:],a[:,16+n:],b[:,16+n:],y[:,16+n:],coin[:,16+n:])

def training(seed,w):
    d=blocks(seed+11,8192,32,False,1)
    rng=np.random.default_rng(seed+12)
    mode=rng.integers(4,size=8192,dtype='i1')
    action=rng.integers(3,size=8192,dtype='i1')
    bias,rec,(z,a,b,y,coin)=history(w,d,mode,32)
    choose=guess(forecasts(w,bias,z,a,b),coin)[np.arange(len(mode)),0,action]
    gross=np.where(choose==y[:,0],1,-1).astype('i1')
    m,loss=train(seed+13,rec,action,gross)
    return m,dict(**d,mode=mode,action=action,return_gross=gross,choice=choose,loss=loss)

def evaluate(seed,w,m):
    calibration=blocks(seed+21,128,48,False,0)
    ca,cm=group(calibration)
    _,x,_=history(w,ca,cm,48)
    h=representation(m,x)
    centers=np.stack([h[cm==k].mean(0) for k in range(4)])
    panel=blocks(seed+31,256,48,True,8)
    d,mode=group(panel)
    bias,x,(z,a,b,y,coin)=history(w,d,mode,48)
    enc=representation(m,x)
    diagnosis=((enc[:,None]-centers)**2).sum(2).argmin(1).astype('i1')
    q=values(m,enc)
    pred=forecasts(w,bias,z,a,b)
    guesses=guess(pred,coin)
    gross=np.where(guesses==y[...,None],1,-1).mean(1)
    out=dict(**prefix('cal',calibration),**prefix('panel',panel),centers=centers,
             mode=mode,bias=bias,hidden=enc,readout=diagnosis,values=q,
             answer=guesses,truth=y,prior=coin,gross=gross,active=decide(q),
             costly=decide(q,[.75,.15,.15]))
    # No training signals downstream. Compare same archives under controlled changes.
    rng=np.random.default_rng(seed+32)
    perm=rng.random(x.shape[:2]).argsort(1)
    xp=x.copy()
    xp[:,:,3]=np.take_along_axis(x[:,:,3],perm,axis=1)
    out['permutation']=perm.astype('i1')
    out['shuffle']=decide(values(m,representation(m,xp)))
    out['shuffle_readout']=((representation(m,xp)[:,None]-centers)**2).sum(2).argmin(1).astype('i1')
    out['swap']=decide(q.reshape(-1,4,3)[:,[1,0,2,3]].reshape(-1,3))
    out['repaired']=decide(q.reshape(-1,4,3)[:,0])
    _,xin,raw=history(w,d,mode,48,internal=True)
    assert np.array_equal(xin,x) and all(np.array_equal(x,y0) for x,y0 in zip(raw,(z,a,b,y,coin)))
    out['alias']=decide(values(m,representation(m,xin)))
    _,xi,_=history(w,panel,np.zeros(len(panel['law']),dtype='i1'),48,invert=True)
    out['inverted_values']=values(m,representation(m,xi))
    out['inverted']=decide(out['inverted_values'])
    out['inverted_answer']=guess(forecasts(w,bias[::4],z[::4],a[::4],b[::4],True),coin[::4])
    out['empirical']=decide(np.where(guess(x[:,:,:3],(d['raw'][:,16:64]>>5)>0)==
                                      (x[:,:,3:]>0),1.,-1.).mean(1))
    out['short']=np.stack([decide(values(m,representation(m,x[:,:k]))) for k in [4,8,16,32]])
    out['twin_truth']=~y[3::4]
    out['twin_action']=decide(values(m,representation(m,x[3::4])))
    return out

def run(i,op):
    assert i in range(len(POOL)) and op in ['fit','verify']
    meta=POOL[i].copy()
    seed=meta['seed']
    path=ROOT/f'artifacts/run_{seed}.zip'
    if op=='fit':
        assert not path.exists()
    d=base_model(seed+1)
    m,log=training(seed,d['base_w'])
    digest=hashlib.sha256(d['base_w'].tobytes())
    for _,v in sorted(m.items()):
        digest.update(v.tobytes())
    meta.update(weights=digest.hexdigest(),schema=1)
    d.update(prefix('model',m))
    d.update(prefix('train',log))
    d.update(evaluate(seed,d['base_w'],m))
    if op=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert meta==saved
    same(d,arrays)
    print(i,seed,op,'OK',meta['weights'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
