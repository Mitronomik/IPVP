"""Cross-check paid events without rollout(), including cost for redundant reservations."""
from fit import *
def verify(s,h,v,action,log,change,p,b,start=4):
    n=len(s);a=np.full(n,start);j=h.astype(int);first=np.ones(n,bool)
    for t in range(log.shape[1]):
        regular=np.where(first,v[:,min(start+t,16)],F[s,j,a])>0
        override=first&(start+t==TIMES[action])&~regular
        k=log[:,t,0];assert np.array_equal(k,regular+override.astype(int)*2)
        count=np.minimum(2,p[:,t].sum(1));total=np.zeros(n,int)
        for i in [0,1]:
            used=(count>i)&(k>0)
            obs=np.where((t+start>=change)[:,None],1,2*b[:,t,i]-1)
            total+=used*obs.sum(1)
            x=log[:,t,i+2]
            assert np.array_equal(x,used*obs[:,0])
            nextid=((j%256)*2+(x>0))
            j=np.where(used,np.where(j>=256,256+nextid%256,nextid),j)
        first&=k==0
        assert np.array_equal(log[:,t,1],2*total-3*regular.astype(int)-3*((action>0)&(t==0)))
        a=np.where(log[:,t,2]!=0,0,np.minimum(a+1,16))
    assert ((log[:,:,0]==2).sum(1)<=1).all()
def main():
    n=262144;s,h,d,v=contexts(rng(0,1),n);r=rng(0,3)
    improve=r.random(n)<.25
    c,p,u,b=world(r,n)
    data=[read('train%d'%i) for i in range(8)]
    a=rng(0,2).integers(0,6,n,dtype='i1')
    for k,item in zip(('s','h','d','action'),(s,h,d,a)):
        assert np.array_equal(item,np.concatenate([part[k] for part in data]))
    assert not np.isin(h,IDS).any() and np.all(MEM[h,-1]==-1)
    verify(s,h,v,a,np.concatenate([part['log'] for part in data]),np.where(improve,c,100),p,b)
    print(n*40,'training steps verified, excluded all four ids')
    w=init(11);x=inputs(h[:64],v[:64],'Past');y=np.arange(64)/64
    def loss(z):return gradient(unpack(z),x,a[:64],y)[0]
    z=pack(w);delta=1e-5
    err=max(abs(pack(gradient(w,x,a[:64],y)[1])-[(loss(z+i)-loss(z-i))/(2*delta) for i in np.eye(len(z))*delta]))
    assert err<1e-8
    print(len(z),'partial derivatives checked, max error',err)
if __name__=='__main__':main()
