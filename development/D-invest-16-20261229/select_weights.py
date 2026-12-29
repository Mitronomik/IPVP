"""Compile a bounded family into precisely the D15 weight format."""
import csv, gzip, json, itertools, sys
from common import *
def grid():
    for f,g,r,m in itertools.product((7,15,19,23),(1,8,16,24,32,0),(1,2,3),range(15,23)):
        for l,d,D in itertools.product(range(11,m,2),(2,5,8,12,16),(12,16,20,24,32,33)):
            if d<D:yield f,g,r,m,l,d,D
def weights(spec):
    f,g,r,m,l,d,D=spec
    w=np.zeros((6,8));b=np.zeros(8)
    def gate(j,m1,m2,coef,offset):
        # score in half-integer units before mask penalties
        w[:,j]=coef;b[j]=offset
        for axis,flag in [(0,m1),(2,m2)]:
            if flag is not None:
                w[axis,j]+=64*(1 if flag else -1)
                b[j]-=64*flag
        w[5,j]+=32;b[j]-=32
    for j,u in enumerate([l,m]):gate(j,1,1,[0,4*r,0,4*(4-r),0,0],16-u+.5)
    age=[0,0,0,0,32,0]
    for j,t in enumerate((d,D),2):gate(j,1,1,age,1.5-t)
    gate(4,0,None,age,.5-f)
    gate(5,1,0,age,1.5-(g or 16))
    gate(6,1,0,[0,4,0,0,0,0],.5 if not g else -16)
    gate(7,1,1,[0]*6,-1.5)
    # sum of 4 flags + 2 per special flag, minus 1.5
    return np.r_[16*w.ravel(),16*b,[.5,.5,.5,.5,1,1,1,0],3.5]
def direct(spec):
    f,g,r,m,l,d,D=spec
    ch,k,o,a=np.indices((2,10,10,33))
    z=r*k+(4-r)*o
    wait=np.where(k==9,f+1,np.where(o==9,g or np.where(k>=4,1,16),np.where(z>=m,1,np.where(z>=l,d,D))))
    return ((ch==0)&(a+1>=wait)).reshape(2,100,33)
def compile_policy(spec):
    p=weights(spec)
    assert p.shape==(65,)
    z=features()@p[:48].reshape(6,8)+p[48:56]
    assert np.min(np.abs(z))>=8
    b=lut(p[None])[0]
    assert np.min(abs(b))>.49999 and np.array_equal(b>0,direct(spec))
    return p,b
def choose(path):
    z=np.loadtxt(path,skiprows=1,delimiter=',')
    specs=np.array(list(grid()))
    assert np.array_equal(z[:,1:8],specs)
    assert np.array_equal(z[:,0],np.arange(len(z))) and np.isfinite(z).all()
    assert np.all((z[:,14:20]>=0)&(z[:,14:20]<=1+1e-10))
    assert np.allclose(z[:,20],.8*z[:,10]+z[:,11:14].sum(1)/15,rtol=0,atol=1.e-10)
    train=z[:,8];e=z[:,20];c=z[:,14:17].min(1);noise=z[:,17:20].max(1)
    profitable=(train>0)&(e>0)
    valid=profitable&(z[:,9]<=.2)&(noise<=.10)
    full=valid&(c>=.60)
    def best(v,mask=True):return int(np.where(mask,np.rint(v*1e10),-np.inf).argmax())
    ids=dict(U=best(train),J=best(e,full) if full.any() else best(c,valid) if valid.any() else best(e),
             F=list(grid()).index((15,1,2,17,15,5,16)))
    counts=dict(size=len(z),train_positive=int((train>0).sum()),exam_positive=int((e>0).sum()),
            both=int(profitable.sum()),with_noise_constraints=int(valid.sum()),all=int(full.sum()))
    info=dict(counts=counts,selected={})
    for key,i in ids.items():
        spec=specs[i].tolist()
        p,b=compile_policy(spec)
        save(key,params=p,logits=b,decisions=b>0,spec=spec,id=i)
        info['selected'][key]=dict(id=i,spec=spec,row=z[i].tolist(),min_margin=float(np.min(abs(b))))
    with open('results/selection.json','x') as out:json.dump(info,out,indent=2)
    print(json.dumps(info))
    # Original unrounded, lossless scanner output. One header per part.
    with open(path,'rb') as src:
        head=next(src)
        for i in range(0,len(z),5000):
            with gzip.open('raw/grid_%05d.csv.gz'%i,'xb') as f:
                f.write(head);f.writelines(itertools.islice(src,5000))
        assert not src.read()
if __name__=='__main__':choose(sys.argv[1])
