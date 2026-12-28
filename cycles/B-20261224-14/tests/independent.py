"""Standalone numerical audit. No imports from the simulation or analysis code."""
from pathlib import Path
import numpy as np
import csv,sys,zipfile,io,itertools,json,hashlib
def read(file):
    with zipfile.ZipFile(file) as z:
        a={p[:-4]:np.load(io.BytesIO(z.read(p)),allow_pickle=False) for p in z.namelist() if p.endswith('.npy')}
        m=json.loads(z.read('metadata.json'))
        if 'shared' in m:
            base=Path('artifacts')/file.name
            assert hashlib.sha256(base.read_bytes()).hexdigest()==m['shared']
            a={**read(base),**a}
        return a
def equal(a,b):np.testing.assert_array_equal(a,b)
def near(a,b):np.testing.assert_allclose(a,b,rtol=3e-6,atol=3e-6)
def net(w,name,v):
    a,b,c,d=[w[name+'/1400/'+p] for p in ('W','b','V','v')]
    return np.tanh(v@a+b)@c+d
def features(x,z,t,u,diff):
    if diff:x,z,t,u=(x+z)/2-t,(x-z)/2,t,u-z[:,None,:]
    first=np.stack([x,z,t],1)
    product=first@first.transpose(0,2,1)/64
    second=product[:,(0,0,0,1,1,2),(0,1,2,1,2,2)]
    ext=np.empty((256,6,10),np.float32)
    ext[:,:,:6]=second[:,None,:]
    ext[:,:,6:9]=u@first.transpose(0,2,1)/64
    ext[:,:,9]=(u*u).mean(2)
    return second,ext
sm=np.asarray([q for q in itertools.product([-1,0,1],repeat=6) if sum(map(abs,q))<=2],float)
def audit(folder,s,g,criteria):
    w=read(folder/f'artifacts/fit_{g}.zip')
    d=read(folder/f'artifacts/test_{g}.zip')
    a=w['actions'].astype(int).ravel()
    left=a&7;right=(a>>3)&7;v=((a>>7)&3)-1;u=((a>>9)&3)-1
    assert (left!=right).all() and max(left.max(),right.max())<6
    assert max(abs(v).max(),abs(u).max())<=1
    code=364+3**(5-left)*v+3**(5-right)*u
    equal(np.bincount(code,minlength=729),d['training_counts'])
    assert len(set(code))<=73 and len(a)==134400
    coef=np.linalg.lstsq(w['calibration'][:,:2],w['calibration'][:,2],rcond=None)[0]
    near(coef,w['coef'])
    rng=np.random.default_rng(g+21)
    ranks=np.argsort(np.argsort(rng.random((256,6)),axis=1),axis=1)
    gain=(2*rng.integers(2,size=(256,6))-1).astype('int8')
    equal(gain,d['signs'])
    hist=rng.standard_normal((17,256,64),dtype=np.float32)
    fut=rng.standard_normal((11,256,128),dtype=np.float32)
    assert hashlib.sha256(hist.tobytes()+fut.tobytes()).digest()==d['streams_sha256'].tobytes()
    measures={};joint=True
    for name in ['normal','ok4','ok6','bad4','bad6','mixA','mixB']:
        def get(k):return d[name+'/'+k]
        count=0 if name=='normal' else 4 if '4' in name else 6
        shared=ranks<count
        bad=shared if name.startswith('bad') else ranks<3 if name=='mixA' else ranks>=3 if name=='mixB' else ranks<0
        equal(shared,get('J'));equal(bad,get('B'))
        def world(h):
            uu=h[1:7].swapaxes(0,1)
            x=h[0]+uu.sum(1)*.5+h[7]*.10
            ref=h[0]+((shared.astype('f')[:,:,None]-.5)*uu).sum(1)
            z=ref+h[8]*.10
            y=h[0]+(((shared&~bad)[:,:,None])*uu).sum(1)*.5
            return x,z,y,ref,uu*gain[:,:,None]
        x,z,y,ref,change=world(hist)
        t=y+.5*hist[9]
        near(np.stack([x,z,t],axis=2),get('hist_XZT'))
        trial=ref[:,None]+change+.1*hist[11:].swapaxes(0,1)
        diff=folder.name.split('-')[-1] in ('both','contrast')
        for hide in (False,True):
            p,r=features(x,z,t*0 if hide else t,trial,diff)
            if not hide:near(r,get('visible_stats'))
            choose=net(w,'gate',p).argmax(-1)
            act=net(w,'local',r.reshape(-1,10)).argmax(-1).reshape(256,6)-1
            q=choose[:,None]*act
            equal(choose,get('no_gate' if hide else 'run'));equal(q,get('no_q' if hide else 'q'))
            if not hide:
                equal(act,get('forced'))
                if 'unpriced_v' in w:
                    alt={**w,'gate/1400/v':w['unpriced_v']}
                    near(w['unpriced_v']-w['gate/1400/v'],[0,.02])
                    equal(net(alt,'gate',p).argmax(1),get('unpriced_run'))
        q=get('q').astype(float)
        x,z,y,ref,change=world(fut)
        near(y,get('y'))
        aa,bb=coef.astype(float)
        base=aa*x.astype(float)+bb*z.astype(float)
        zero=aa*x.astype(float)+bb*(ref.astype(float)+.10*fut[10])
        alt=zero+bb*(q[:,:,None]*change).sum(1)
        pred=np.where(abs(q).sum(1)[:,None]>0,alt,base)
        near(pred,get('pred'));near(base,get('base'))
        err=(pred-y)**2;old=(base-y)**2
        mse=err.mean(1);before=old.mean(1)
        near(mse,get('mse'));near(before,get('old_mse'))
        best=before.copy()
        for block in np.array_split(sm[abs(sm).sum(1)>0],6):
            expected=zero[:,None,:]+bb*(block@change)
            best=np.minimum(best,((expected-y[:,None,:])**2).mean(2).min(1))
        near(best,get('short_mse'))
        worked=(abs(q).sum(1)>2)&(mse<=.5*before)&(mse<=.8*best)
        for sl in [slice(64),slice(64,None)]:worked&=err[:,sl].mean(1)<old[:,sl].mean(1)
        equal(worked,get('worked'))
        rand=get('random').astype(float)
        equal(abs(q).sum(1),abs(rand).sum(1))
        rnd=np.where(abs(rand).sum(1)[:,None]>0,zero+bb*(rand[:,:,None]*change).sum(1),base)
        near(((rnd-y)**2).mean(1),get('random_mse'))
        exact=(q==-gain*bad).all(1).mean()
        measures[name]=get('run').mean(),worked.mean(),exact
        if name.startswith('bad'):
            joint&=bool(measures[name][0]>=.75 and worked.mean()>=.60 and mse.mean()<best.mean()
                        and mse.mean()<=.60*min(before.mean(),((rnd-y)**2).mean()))
        if name.startswith('ok'):joint&=bool(measures[name][0]<=.25)
    joint&=bool(.5*(measures['mixA'][2]+measures['mixB'][2])>=.5)
    assert int(joint)==criteria[g]
    print(folder,s,g,'joint',int(joint),'verified',flush=True)
if __name__=='__main__':
    folder=Path(sys.argv[1])
    for s in sys.argv[2:]:
        table={int(r['seed']):int(r['joint']) for r in csv.DictReader((folder/f'results/{s}/criteria.csv').open())}
        assert len(table)==(5 if s=='pilot' else 16)
        for g in table:audit(folder,s,g,table)
