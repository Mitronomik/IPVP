"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from analyze import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
LIB=ct.CDLL(str(Path('../audit24/check.so').resolve()))
LIB.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
LIB.score.restype=None
def check_values(gaps,truth):
    a=np.ascontiguousarray(gaps,dtype='u1').reshape(-1,200)
    pmf=np.array([[comb(8,k)*v**k*(10-v)**(8-k)/1e8 for k in range(9)] for v in [5,7]])
    out=np.empty((len(a),3));LIB.score(a.ctypes.data,len(a),pmf.ctypes.data,out.ctypes.data)
    err=np.max(abs(out-np.array(truth).reshape(-1,3)))
    assert err<1e-10
    return err
def verify_tape(g,k,bits):
    packed=bits[:,0,0]
    assert not bits[:,0,1].any()
    n,m=k.shape[:2];assert k.max()<=8 and k.min()>=0 and (g[:,1,99]>128).all()
    ii,ss,t=np.nonzero(np.unpackbits(packed,axis=-1))
    seq=ii*m+ss
    begin=np.r_[True,seq[:-1]!=seq[1:]]
    assert begin.sum()==n*m
    last=np.where(begin,-1,np.roll(t,1))
    recent=np.where(begin,9,np.roll(k[ii,ss,t],1)).astype(int)
    older=np.where(begin,9,np.roll(recent,1))
    assert np.array_equal(t-last,g[ii,0,10*recent+older])
    end=np.r_[begin[1:],True]
    assert np.all(t[end]+g[ii[end],0,10*k[ii[end],ss[end],t[end]].astype(int)+recent[end]]>=128)
    a=np.zeros((n,1,2,m,4,2),'i2')
    np.add.at(a[:,0,0,:,:,0],(ii,ss,t//32),5*k[ii,ss,t].astype(int)-22)
    np.add.at(a[:,0,0,:,:,1],(ii,ss,t//32),1)
    return a
def eq(x,y):
    np.testing.assert_allclose(x,y,atol=2e-14,rtol=0)
def tape(b,g):
    r=read(f'tape{b}');idx=r['idx']
    assert np.array_equal(idx,np.unique(idx))
    order=[i for k in range(6) for i in [4*k,4*k+1,4*k+2,4*k+3,24+k]]
    gg=g[idx]
    for k in range(8):
        tau,w=worlds(b,k+100,len(idx),30)
        bits=actions(gg,w)
        assert [hashlib.sha256(a.tobytes()).hexdigest() for a in [tau,w,bits]]==list(r['hashes'][k])
        raw=verify_tape(gg[:,0],w,bits)
        assert np.array_equal(raw[:,0][:,:,order],r['obs'][k])
        for z,n in enumerate([10,20,30]):
            f=features(raw[:,:,:,order[:n]])[:,0]
            for i,s in enumerate(SEEDS):
                y=score(read(f'A{s}'),f)
                eq(y,r['a'][i,z,k])
                assert np.array_equal(y>0,r['a'][i,z,k]>0)
    return r
def audit():
    check_lock()
    seen=previous();errors=[];count=0;n=0;slots=0;forecast=[]
    for b in [*range(701,713),*range(801,813)]:
        with np.load(prior_dir(b//100+15)/f'bank{b}.npz') as u:tape(b,u['gaps'])
    for b in BLOCK:
        z=read(f'bank{b}');g=z['gaps'][:,0]
        real=truth(b)
        for x in read(f'genes{b}')['x'].reshape(-1,7):
            sig0=sig(x);assert sig0 not in seen;seen.add(sig0);count+=1
        for t in range(0,len(g),64):
            d=lut(z['weights'][t:t+64])>0
            assert np.array_equal(g[t:t+64],np.where(d.any(3),d.argmax(3)+1,129))
        errors.append(check_values(g,real))
        base=verify_tape(g,z['k'],z['bits'])
        a=z['ids63'];ids=a.reshape(-1,63)
        total=base[...,0].sum((1,2,3,4))
        assert (total[a]<0).all() and np.array_equal(total[a[:,0]],total[a[:,1]])
        assert np.array_equal(a[:,0]!=a[:,1],np.arange(63)==z['target63'][:,None])
        j=np.array([float(w[0]) for w in real])
        assert (np.sum(j[ids]>0,1)==z['plus63'].ravel()).all()
        f=inputs(base)[:,0]
        h=read(f'lock{b}');o=read(f'out{b}');q=tape(b,z['gaps'])
        n+=len(q['idx'])
        assert np.array_equal(np.unique(h['who']),q['idx'])
        for si,s in enumerate(SEEDS):
            v=score(read(f'A{s}'),f[:,:33])
            w=np.array([sorted(row,key=lambda i:-v[i])[:2] for row in ids])
            assert np.array_equal(w,h['who'][si])
            eq(o['j'][si],j[w])
            raw=np.concatenate([v[w][...,None],np.broadcast_to([0,1],w.shape)[...,None],f[w][...,33:],f[w][...,3:6]],-1)
            eq(raw,h['x'][si])
            for ci,cost in enumerate([(4,1),(1,4),(1,1),(4,4)]):
                c=np.broadcast_to(cost,w.shape)
                y=np.maximum(-j[w],0)*c
                eq(o['cost'][si,ci],y)
                L=read(f'L{s}')
                predicted=np.maximum(0,score(L,cat(raw,(c>1).astype(float))))
                eq(predicted,h['loss'][si,ci])
                forecast.append((b,np.mean((predicted-y)**2),np.mean((L['base'][(c>1).astype(int)]-y)**2)))
                for mi,mode in enumerate(MODES):
                    plan=h['budget'][si,mi,ci]
                    if mi<4:
                        r=[predicted,h['loss'][si,[1,0,2,3][ci]],h['loss'][si,2],L['base'][(c>1).astype(int)]][mi]
                        v10,v30=[score(read(f'V{size}_{s}'),cat(raw,r)) for size in (10,30)]
                        left=v30[:,0]+v10[:,1];right=v30[:,1]+v10[:,0]
                        choice=np.where(np.maximum(left,right)<=0,20,np.where(left>right,30,10))
                    elif mi<7 or mi==9:choice=np.full(len(w),[20,30,10,0,0,0][mi-4])
                    else:
                        v0=c if mode=='Price' else predicted
                        choice=np.where(v0[:,0]>v0[:,1],30,np.where(v0[:,0]<v0[:,1],10,20))
                    assert np.array_equal(plan[:,0],choice)
                    assert (plan.sum(1)==(0 if mi==9 else 40)).all()
                    take=np.zeros((len(w),8,2),bool)
                    for slot in (0,1):
                        for r in (10,20,30):
                            keep=plan[:,slot]==r
                            ix=np.searchsorted(q['idx'],w[keep,slot])
                            take[keep,:,slot]=q['a'][si,r//10-1][:,ix].T>0
                    assert np.array_equal(take,o['take'][si,mi,ci])
                    pay=np.where(j[w]>0,j[w],j[w]*c)
                    eq(o['lost'][si,mi,ci],take*y[:,None,:])
                    eq(o['net'][si,mi,ci],(pay[:,None,:]*take).sum(2)*.5-(.005 if mi!=9 else 0))
                    slots+=take.size
    for b,row in zip(BLOCK,rows('forecast')):
        eq([float(row['mse']),float(row['base'])],np.mean([r[1:] for r in forecast if r[0]==b],0))
    print('OK signatures',count,'max C++ deviation',max(errors),'unique test nominees by block',n,'finalist decisions',slots)
if __name__=='__main__':audit()
