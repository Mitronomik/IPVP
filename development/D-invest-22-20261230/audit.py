"""Saved evidence audit with alternate state reconstruction and arithmetic."""
from analyze import *
import json,gzip,ctypes as ct
from math import comb
from fractions import Fraction as Q
LIB=ct.CDLL(str(Path('../audit22/check.so').resolve()))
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
def main():
    seen=previous();errors=[];count=0
    for b in BLOCK:
        z=read(f'bank{b}');ev=read(f'evidence{b}');g=z['gaps'][:,0]
        goals=truth(b)
        for x in read(f'genes{b}')['x'].reshape(-1,7):
            sig0=sig(x);assert sig0 not in seen;seen.add(sig0)
        for t in range(0,len(g),64):
            d=lut(z['weights'][t:t+64])>0
            assert np.array_equal(g[t:t+64],np.where(d.any(3),d.argmax(3)+1,129))
        errors.append(check_values(g,goals))
        base=verify_tape(g,z['k'],z['bits'])
        total=base[...,0].sum((1,2,3,4))
        for t in range(9):
            if t:
                base=np.concatenate([base,verify_tape(g,ev['k'][t-1],ev['bits'][t-1])],3)
            assert base.shape[3]==10+5*t and np.array_equal(inputs(base)[:,0],ev['F'][t])
        for k in WIDTH:
            y=read(f'paths{b}_{k}')
            a=z[f'ids{k}'];idx=a.reshape(-1,k)
            n=len(idx);ix=np.arange(n)
            assert (total[a]<0).all() and np.array_equal(total[a[:,0]],total[a[:,1]])
            assert np.array_equal(a[:,0]!=a[:,1],np.arange(k)==z[f'target{k}'][:,None])
            expected=(np.arange(k)==z[f'target{k}'].repeat(2)[:,None])&z[f'plus{k}'].reshape(-1,1).astype(bool)
            assert np.array_equal(np.sign(np.array([float(v[0]) for v in goals]))[idx],np.where(expected,1,-1))
            for j,s in enumerate(SEEDS):
                V=ev['V'][j];F=ev['F']
                assert np.allclose(score(read('A'+str(s)),F[...,:33]),V,atol=1e-14,rtol=0)
                order=np.argsort(-V[0,idx],axis=1,kind='stable')
                gate_net=read(f'G{s}')
                for mode in POL:
                    pre=f'{s}_{mode}_'
                    H=y[pre+'pick']
                    paid=np.zeros_like(idx)
                    killed=np.zeros_like(idx,bool)
                    for t in range(8 if mode not in ('Now','Zero') else 0):
                        assert np.array_equal(np.unpackbits(y[pre+'mask'][:,t],axis=1)[:,:k],~killed)
                        v=V[paid,idx]
                        if mode in ('N','Return'):
                            alt=np.where((paid>0)&(~killed),np.maximum(v,0),0)
                            sorted_alt=np.sort(alt,axis=1)
                            m=np.where(alt==sorted_alt[:,[-1]],sorted_alt[:,[-2]],sorted_alt[:,[-1]])
                            f=F[paid,idx]
                            x=np.concatenate([np.stack([v,m,v-m,abs(v-m),1/(10+5*paid),paid==0],-1),f[...,33:]],-1)
                            priority=score(gate_net,x)
                            assert np.array_equal(priority,y[pre+'priority'][:,t])
                        elif mode=='Greedy':priority=v
                        if mode in ('N','Return','Greedy'):
                            q=np.where(killed,-np.inf,priority).argmax(1);q[killed.all(1)]=-1
                        elif mode in ('One','Fixed4','Equal'):
                            q=order[:,dict(One=0,Fixed4=t//2,Equal=t%k)[mode]]
                        else:
                            original=y[f'{s}_N_pick'][:,t]
                            r=np.where(original<0,-1,(order==original[:,None]).argmax(1))
                            r=r[(ix-2)%n];q=np.where(r<0,-1,order[ix,r])
                        assert np.array_equal(q,H[:,t]),(b,k,s,mode,t)
                        ok=ix[q>=0];c=q[ok]
                        paid[ok,c]+=1
                        after=V[paid[ok,c],idx[ok,c]]
                        assert np.array_equal(after,y[pre+'received'][ok,t])
                        if mode in ('N','Greedy'):killed[ok,c]=after<=0
                    assert np.array_equal(paid,y[pre+'paid'])
                    allowed=((paid>0)|(mode=='Now'))&~killed
                    final=np.column_stack([np.zeros(n),np.where(allowed,V[paid,idx],-np.inf)]).argmax(1)-1
                    assert np.array_equal(final,y[pre+'final'])
                    assert (paid.sum(1)<=8).all()
                    if mode not in ('Zero','Now') and k==63:assert (paid.sum(1)==8).all()
                    count+=n
        print(b,'OK',flush=True)
    print('Checked decisions',count,'max discrepancy J/O/Z',max(errors))
if __name__=='__main__':main()
