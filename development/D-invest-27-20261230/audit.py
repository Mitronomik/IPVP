"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from market import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
LIB=ct.CDLL(str(Path('../audit27/check.so').resolve()))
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
    for k in range(16):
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
