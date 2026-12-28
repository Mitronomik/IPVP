import hashlib,sys
import numpy as np
from cohort import ROOT,POOL
from learner import choose,features,report,fit,read,save,same
from world import lamp,payment,distinct,panel

def episode(seed,stage,models,n):
    rng=np.random.default_rng(seed)
    h=rng.random((n,4,6))<.60
    who=rng.integers(4,size=n,dtype='i1')
    a=rng.integers(15,size=n,dtype='i1')
    if stage!='first':
        a[rng.random(n)<.38]=-1
    y=lamp(h,who,a)
    b=choose(models['last'],h,a,y) if stage=='first' else distinct(rng,a,15)
    z=lamp(h,who,b)
    guess=rng.integers(5,size=n,dtype='i1') if stage=='answer' else report(models['answer'],h,a,y,b,z)
    return dict(h=h,truth=who,a=a,y=y,b=b,z=z,guess=guess,reward=payment(who,guess))

def train(seed):
    d={}
    models={}
    digest=hashlib.sha256()
    for i,(tag,n) in enumerate([('answer',65536),('last',49152),('first',32768)]):
        t=episode(seed+2*i+1,tag,models,n)
        a,y,b,z=t['a'],t['y'],t['b'],t['z']
        if tag=='first':
            x=features(t['h'],np.full_like(a,-1),np.zeros_like(y),a)
        else:
            x=features(t['h'],a,y,b,z if tag=='answer' else None)
        m,trace=fit(seed+2*i+2,x,t['reward'],t['guess'] if tag=='answer' else None)
        models[tag]=m
        for k,w in sorted(m.items()):
            digest.update(w.tobytes())
            d[tag+'_model_'+k]=w
        d[tag+'_loss']=trace
        d.update({tag+'_'+key:v for key,v in t.items()})
    return d,models,digest.hexdigest()

def exam(seed,m):
    d=panel(seed)
    h=d['board'].repeat(4,0)
    truth=np.tile(np.arange(4,dtype='i1'),len(d['board']))
    missing=np.full_like(truth,-1)
    blank=np.zeros(len(truth),bool)
    a=choose(m['first'],h,missing,blank)
    y=lamp(h,truth,a)
    b=choose(m['last'],h,a,y)
    alt=choose(m['last'],h,a,~y)
    single=choose(m['last'],h,missing,blank)
    def test(name,x,w):
        t=lamp(h,truth,x)
        v=lamp(h,truth,w)
        if name=='noise':
            v^=d['fault'].repeat(4)
        guess=report(m['answer'],h,x,t,w,v)
        d[name]=np.stack([x,t,w,v,guess],-1).reshape(-1,4,5).astype('i1')
    test('active',a,b)
    test('wrong_branch',a,alt)
    test('one',missing,single)
    test('noise',a,b)
    test('static',np.zeros_like(truth),np.ones_like(truth))
    for k in ['fixed','random_pair']:
        test(k+'_trial',*d[k].repeat(4,0).T)
    return d

def run(i,mode):
    assert 0<=i<len(POOL) and mode in ('fit','verify')
    meta=POOL[i].copy()
    seed=meta['seed']
    path=ROOT/f'artifacts/trial_{seed}.zip'
    if mode=='fit':
        assert not path.exists()
    d,models,meta['weights']=train(seed)
    d.update(exam(seed,models))
    meta['schema']=1
    if mode=='fit':
        save(path,meta,d)
    saved,arrays=read(path)
    assert meta==saved
    same(d,arrays)
    print(i,seed,mode,'OK',meta['weights'],hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
