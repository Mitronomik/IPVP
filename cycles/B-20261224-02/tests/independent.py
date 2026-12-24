"""Rescore persisted networks without importing any associated training code."""
import io,json,zipfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'B-20261224'/'tests'))
import audit as old

def arr(z,k):return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def weights(z,prefix=''):
    keys='W b U u F f V v R t'.split()
    return {k:arr(z,prefix+'weights/'+k).astype(float) for k in keys}
def check_r():
    errors=[]
    for f in sorted(Path('artifacts').glob('b*.zip')):
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            meta=json.loads(z.read('metadata.json'));p=weights(z)
            x=arr(z,'episodes')
            assert x.shape==(2400,256) and x.dtype==np.uint32
            s,g=old.box(p) if meta['task']=='b0' else old.b5(p,False)
            a=meta['metrics']
            errors.append(max(abs(s-a['accuracy']),abs(g-a['gain'])))
            print(f.stem,'abs error',errors[-1],flush=True)
    print('R models',len(errors),'max abs error',max(errors))
    assert len(errors)==32 and max(errors)<1e-5

def verify_x_weights(p,kind):
    # Scalar rollout using float64, one world at a time. No training/evaluator imports.
    import itertools
    def step(state,a):
        z,r=np.split(old.sig(a@p['W'][:7]+state@p['W'][7:]+p['b']),2)
        return z*state+(1-z)*np.tanh(a@p['U'][:7]+(r*state)@p['U'][7:]+p['u'])
    def head(h,k,l):
        return np.tanh(h@p['F']+p['f'])@p[k]+p[l]
    result=[]
    for b,s,rare,order in itertools.product(range(2),range(3),range(3),[(0,2,1),(2,1,0),(1,0,2)]):
        h=np.zeros(16)
        table={}
        for j in order:
            x=np.zeros(7)
            x[j]=1
            x[3]=(2*b-1)*(1 if j==rare else -1)
            x[4]=2*b-1
            x[5]=1 if j==s else -1
            if kind=='seq':h=step(h,x)
            else:table[j]=step(np.zeros(16),x)
        if kind=='seq':logits=head(h,'R','t')
        else:
            u=np.array([head(table[j],'R','t') for j in range(3)])
            logits=np.r_[u[:,0],np.mean(u[:,1])]
        vals=old.sig(logits)-np.array([.03,.03,.03,0])
        actions=np.flatnonzero(vals==max(vals))
        for a in actions:
            start=h if kind=='seq' else table[a] if a!=3 else np.mean(list(table.values()),0)
            for mode in (0,1):
                for noise,prob in [(0,.85),(1,.15)]:
                    lamp=b^int(mode and a!=rare)^noise
                    after=np.zeros(7)
                    if a!=3:after[a]=1;after[6]=2*lamp-1
                    cash,reg=head(step(start,after),'V','v')
                    choose=1 if reg>cash else .5 if reg==cash else 0
                    reward=.5+(.4 if mode else -.4)*choose-.03*int(a!=3)
                    result.append(prob*reward/(108*len(actions)))
    return sum(result)
def check_x():
    errors=[];contexts={}
    for f in sorted(Path('artifacts').glob('x*.zip')):
        with zipfile.ZipFile(f) as z:
            assert z.testzip() is None
            meta=json.loads(z.read('metadata.json'));x=arr(z,'episodes')
            assert x.shape==(3000,256) and x.dtype==np.uint16
            assert np.all(((x>>1)&3)<=2) and np.all(((x>>6)&3)<=2)
            assert np.all((((x>>8)&3)!=3)|(((x>>10)&1)==0)) and np.max(x)<8192
            d=sum((((x>>j)^x)&1) for j in (3,4,5))
            assert np.max(d)==1 and np.min(d)==0
            i=meta['index']
            if i in contexts:assert np.array_equal(x&255,contexts[i])
            else:contexts[i]=x&255
            for role in ['active','observer']:
                p=weights(z,role+'/')
                score=verify_x_weights(p,meta['kind'])
                a=meta['metrics'][role]
                assert abs(a['none']['accuracy']-.5)<1e-10
                assert abs(a['hidden_y']['accuracy']-.5)<1e-10
                errors.append(abs(score-a['primary']['utility']))
                print(f.stem,role,'float64 utility',score,'abs error',errors[-1])
    print('X models',len(errors),'max abs error',max(errors))
    assert len(errors)==20 and len(contexts)==5 and max(errors)<1e-5
if __name__=='__main__':check_r();check_x()
