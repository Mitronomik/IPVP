"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from analyze import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
LIB=ct.CDLL(str(Path('../audit21/check.so').resolve()))
LIB.score.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
LIB.score.restype=None
def check_values(gaps,truth):
    a=np.ascontiguousarray(gaps,dtype='u1').reshape(-1,200)
    pmf=np.array([[comb(8,k)*v**k*(10-v)**(8-k)/1e8 for k in range(9)] for v in [5,7]])
    out=np.empty((len(a),3));LIB.score(a.ctypes.data,len(a),pmf.ctypes.data,out.ctypes.data)
    err=np.max(abs(out-np.array(truth).reshape(-1,3)))
    assert err<1e-10
    return err
def unpack(b,stream,g):
    pieces=[read(f'world{b}_{stream}_{j}') for j in range(3)]
    def merge(key):return np.concatenate([a[key] for a in pieces])
    code=merge('code');bits=merge('buy')
    m=code.shape[1];N=len(code);k=np.stack([code>>4,code&15],-1).reshape(N,m,128)
    assert k.max()<=8 and (g[:,1,99]>128).all()
    # reconstruct directly on the purchased instants, including elapsed time
    ii,ss,t=np.nonzero(np.unpackbits(bits,axis=-1))
    seq=ii*m+ss
    begin=np.r_[True,seq[:-1]!=seq[1:]]
    assert begin.sum()==N*m
    last=np.where(begin,-1,np.roll(t,1))
    recent=np.where(begin,9,np.roll(k[ii,ss,t],1)).astype(int)
    older=np.where(begin,9,np.roll(recent,1))
    assert np.array_equal(t-last,g[ii,0,10*recent+older])
    end=np.r_[begin[1:],True]
    assert np.all(t[end]+g[ii[end],0,10*k[ii[end],ss[end],t[end]].astype(int)+recent[end]]>=128)
    a=np.zeros((N,2,m,4,2),'i2')
    np.add.at(a[:,0,:,:,0],(ii,ss,t//32),5*k[ii,ss,t].astype(int)-22)
    np.add.at(a[:,0,:,:,1],(ii,ss,t//32),1)
    return a
def check():
    seen=seen_before()
    dev=[];nc=nr=0
    for b in BLOCK:
        z,p,d=[read(t+str(b)) for t in ['bank','plan','duel']]
        g=z['gaps'][:,0]
        for x in z['genes']:
            y=sig(x);assert y not in seen;seen.add(y)
        truth=values(b)
        for i in range(0,len(g),64):
            tbl=lut(z['weights'][i:i+64])
            checknet(tbl,z['genes'][i:i+64])
            assert np.array_equal(g[i:i+64],np.where((tbl>0).any(-1),(tbl>0).argmax(-1)+1,129))
        dev.append(check_values(g,truth))
        a=np.concatenate([unpack(b,m,g) for m in (2,3)],2)
        f=unpack(b,4,g)
        assert np.array_equal(a,z['obs']) and np.array_equal(f,d['obs'])
        for n in NOBS:
            for k in SIZES:
                ids=z[f'ids{n}_{k}'];side=z[f'plus{n}_{k}']
                target=z[f'target{n}_{k}']-1
                amounts=a[:,:,:n,: ,0].sum((1,2,3))
                assert np.all(amounts[ids]<0) and np.array_equal(amounts[ids[:,0]],amounts[ids[:,1]])
                assert np.array_equal(ids[:,0]!=ids[:,1],np.arange(k)==target[:,None])
                assert (side.sum(1)==1).all()
                for r,group in enumerate(ids.reshape(-1,k)):
                    assert len(set(group))==k
                    for j,i in enumerate(group):
                        val=truth[i][0]
                        assert val>0 if (side.ravel()[r] and j==target[r//2]) else val<0
                nc+=len(ids)
                b0=panel(a[:,:,:n],ids);fresh=panel(f,ids)
                ix=np.arange(len(b0));active=rawtotal(b0)
                for s in SEEDS:
                    prefix=f'b{n}_{k}_{s}_'
                    for old in [True,False]:
                        net,gate=model(s,old)
                        plan=split(p,n,k,s,old)
                        score0=score(net,features(b0))
                        assert np.array_equal(plan['pred'],score0)
                        c=1+score0[:,1:].argmax(1)
                        assert np.array_equal(c,plan['chall'])
                        choose=lambda v:np.where(v[ix,c]>v[:,0],c,0)
                        now=choose(score0)
                        gap=score0[ix,c]-score0[:,0]
                        diff=b0[ix,c,...,0].sum((1,3))/40
                        x=np.column_stack([score0[:,0],score0[ix,c],gap,np.abs(gap),diff.mean(1),diff.std(1),(diff>0).mean(1)])
                        q=score(gate,x)>0.005
                        assert np.array_equal(q,plan['ask'])
                        x2=features(np.concatenate([b0,fresh],3))
                        later=choose(score(net,x2))
                        def same(policy,val):
                            assert np.array_equal(d[prefix+policy],val),(b,n,k,s,policy)
                        same('D20' if old else 'N',np.where(q,later,now))
                        if old:continue
                        same('immediate',now);same('always',later);same('zero',np.zeros(len(b0)))
                        x3=features(b0);x3[...,0]=1/(n+40)
                        same('repeat',np.where(q,choose(score(net,x3)),now))
                        total=active+rawtotal(fresh)
                        same('sum',np.where(q,choose(total),0))
                        near=1+active[:,1:].argmax(1)
                        same('classic',np.where(total[ix,near]>0,near,0))
                        nr+=len(ix)
        print('checked',b,flush=True)
    print('matched pairs including all variants',nc,'decisions per policy',nr,'max J/O/Z error',max(dev))
if __name__=='__main__':
    from operators17 import check as checknet
    check()
