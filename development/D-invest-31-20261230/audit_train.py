"""Recompute receipts using explicit sign slots, ranks and chronological sums."""
from learn import *
def receipts(c,p,z):
    n=len(p);used=np.minimum(2,p.sum(2))
    sig=np.zeros((n,96,2),'i1');score=np.full((n,96),-3,int)
    for k in range(2):
        on=used>k
        for j in range(4):
            paid=np.where(np.arange(1,97)>=c[:,None],1,2*z[:,:,k,j]-1)*on
            score+=paid*2
            if j==0:sig[:,:,k]=paid
    return score,sig
def main():
    x,a,nxt,pay=dataset()
    w=params(11);flat=pack(w);delta=1e-5
    def loss(z):return deriv(unpack(z),x[:128],a[:128],pay[:128])[0]
    grad=deriv(w,x[:128],a[:128],pay[:128])[1]
    err=np.max(abs(pack(grad)-[(loss(flat+j)-loss(flat-j))/(2*delta) for j in np.eye(len(flat))*delta]))
    assert err<1e-8
    print(len(flat),'gradient entries',err)
    off=0
    for i in range(16):
        s,c,p,z,d,pk,choice=samples(i);q=read('train%02d'%i)
        n=len(s);assert np.array_equal(s,q['s']) and np.min(s)>0
        rewards,signals=receipts(c,p,z)
        reg=q['log'][:,:,0];A=q['actions']
        h=np.ones(n,int);age=np.zeros(n,int);opened=np.zeros(n,bool)
        due=np.full(n,200);shift=np.zeros(n);peak=np.zeros(n,int)
        hist=np.zeros((n,8),'i1')
        idx=np.full_like(A,-1,dtype=int);idx[A>=0]=np.arange((A>=0).sum())+off
        returns=np.zeros(n,int);nxtid=np.full(n,-1)
        for t in reversed(range(96)):
            returns+=q['log'][:,t,1]
            m=A[:,t]>=0
            k=idx[m,t]
            assert np.array_equal(nxt[k],nxtid[m]) and np.array_equal(a[k],A[m,t])
            assert np.array_equal(pay[k]*256,returns[m])
            returns[m]=0;nxtid[m]=k
        for t in range(96):
            now=F[s,h,age]+shift*age/16
            now[(peak!=0)&(peak==age)]=.25
            can=(now<=0)&(age==4)&(hist[:,-1]<0)&~opened
            if t>=4:can&=~reg[:,t-4:t].any(1)
            assert np.array_equal(A[:,t],np.where(can,choice[t],-1))
            ids=idx[can,t]
            assert np.array_equal(x[ids,0],np.full(len(ids),(t+1)/96))
            assert np.array_equal(x[ids,1:]*4,profiles(s[can],h[can],shift[can],peak[can]))
            order=A[:,t]>0;opened|=order;due[order]=t+3*(A[order,t]-1)
            code=np.where(now>0,1,np.where(due==t,2,0));due[code!=0]=200
            assert np.array_equal(reg[:,t],code)
            watched=signals[:,t]*(code>0)[:,None]
            assert np.array_equal(watched,q['log'][:,t,2:])
            assert np.array_equal(q['log'][:,t,1],(code>0)*rewards[:,t]+3*(code==2)-3*order)
            for bit in watched.T:
                use=bit!=0;hist[use]=np.c_[hist[use,1:],bit[use]]
            hit=watched[:,0]!=0;age=np.where(hit,0,np.minimum(age+1,16))
            h=(1<<np.count_nonzero(hist,1))+((hist>0)*(1<<np.arange(7,-1,-1))).sum(1)
            shift[hit]=d[t,hit]*(hist[hit,-1]<0);peak[hit]=pk[t,hit]*(hist[hit,-1]<0)
        off+=int((A>=0).sum())
    assert off==len(a)
    print('OK',16*n*96,'steps',off,'transitions',sum(a>0),'orders')
if __name__=='__main__':main()
