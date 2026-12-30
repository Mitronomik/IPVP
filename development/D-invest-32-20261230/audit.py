"""Saved-result audit. Separate recurrent calculation and explicit two-register executor."""
from analyze import get
from exam import *
def gru(w,x):
    def mul(i,j,width,X):return np.einsum('bi,ij->bj',X,w[i:j].reshape(-1,width))
    h=np.zeros((len(x),12))
    for t in range(x.shape[1]):
        xx=x[:,t,:]
        pre=mul(0,96,24,xx)+mul(96,384,24,h)+w[384:408]
        update,reset=np.split(.5+.5*np.tanh(pre/2),2,axis=1)
        tmp=mul(408,456,12,xx)+mul(456,600,12,h*reset)+w[600:612]
        h=(1-update)*h+update*np.tanh(tmp)
    return mul(612,636,2,h)+w[636:]
def main():
    check('LOCK.sha256')
    W=np.stack([read('fit'+str(i))['path'][-1] for i in SEEDS])
    prof={(r['panel'],int(r['block']),int(r['seed']),r['method']):r for r in rows('profiles')}
    counts=0;paired=0;err=0
    for b in BLOCKS:
        arch=read(str(b))
        for panel,(lens,n,k) in PANEL.items():
            r=rng(b,k);scores=[];acts=[]
            for L in lens:
                z=get(arch,panel,L)
                for key,val in make(r,n,L,ordered=panel=='Ordered').items():
                    assert np.array_equal(z[key],val)
                assert not z['s'].any()
                f=F[0,z['h'][:,None],z['ids']]
                x=z['src'];q=z['q']
                assert np.all(np.sum(x[0]!=x[1],1)==2) and np.array_equal(x[0].sum(1),x[1].sum(1))
                if panel=='Ordered':assert np.array_equal(f,F[0,z['h'],5:])
                else:assert np.all((f>0).sum(1)==L//4)
                y=np.empty((2,n),int)
                for branch in [0,1]:
                    regs=np.zeros((n,2),int);first=np.zeros(n,int)
                    for t in range(L):
                        ix=np.flatnonzero(f[:,t]>0);slot=(x[branch,ix,t]+1)//2
                        regs[ix,slot]=z['bits'][ix,slot]
                        hit=(first==0)&(x[branch,:,t]==q)&(f[:,t]>0)
                        first[hit]=t+1
                    assert np.array_equal(first,z['first'][branch]) and ((first>0)==branch).all()
                    state=regs[np.arange(n),(q+1)//2];truth=z['bits'][np.arange(n),(q+1)//2]
                    y[branch]=8*truth*np.where(state==0,1,state)
                a=z['act']
                assert np.array_equal(z['pay2'],np.where(a==1,5,y))
                assert ((a==0)|(a==1)).all()
                assert np.array_equal(a[5],a[0,:,::-1])
                assert (a[7]==(z['d']>=10)).all() and (a[8]==1).all() and (a[9]==0).all()
                assert a[10,:,0].all() and not a[10,:,1].any()
                expected31=z['v31'].argmax(-1)>0
                assert (a[6]==expected31[:,None,:]).all()
                for j,seed in enumerate(SEEDS):
                    with np.load(sibling(31)/('raw/Full%d.npz'%seed)) as old:w=old['path'][-1]
                    data=np.c_[z['d']/96+1/96,F[0,z['h']]/4]
                    start=0
                    for sz in (32,16,6):
                        stop=start+data.shape[1]*sz
                        data=np.einsum('bi,ij->bj',data,w[start:stop].reshape(-1,sz))+w[stop:stop+sz]
                        if sz!=6:data=np.tanh(data)
                        start=stop+sz
                    np.testing.assert_allclose(data*128,z['v31'][j],rtol=0,atol=1e-10)
                    assert np.array_equal(data.argmax(1)>0,expected31[j])
                for method in range(5):
                    inp=np.stack(np.broadcast_arrays(f/4,x,q[:,None],z['d'][:,None]/16),axis=-1).reshape(2*n,L,4)
                    if method==1:inp=inp[:,:4]
                    if method==2:inp[:,:,0]=0
                    if method==3:inp[:,:,1]=0
                    if method==4:inp[:,:,1:3]*=-1
                    for j,w in enumerate(W):
                        Q=gru(w,inp).reshape(2,n,2)*4
                        err=max(err,np.abs(Q-z['pred'][method,j]).max())
                        assert err<1e-10 and np.array_equal(Q.argmax(-1),a[method,j])
                counts+=a.size;paired+=n
                scores.append(z['pay2']);acts.append(a)
            A=np.concatenate(acts,-1);V=np.concatenate(scores,-1)
            for i,method in enumerate(METHODS):
                for j,seed in enumerate(SEEDS):
                    row=prof[panel,b,seed,method];u,v=A[i,j]
                    bal=(u.sum()+len(v)-v.sum())/(2*len(v))
                    for key,val in [('pair',np.mean(u>v)),('rescue',u.mean()),('redundant',v.mean()),('balanced',bal),
                                    ('actual',V[i,j].mean()/2),('expected',3.25-(2.5*(1-u.mean())+1.5*v.mean())/2)]:
                        assert abs(float(row[key])-val)<1e-12
        print(b,'OK',flush=True)
    for r in rows('tests'):
        mat=np.array([float(i['diff']) for i in rows('operands') if i['panel']==r['panel'] and i['test']==r['test']]).reshape(12,5)
        assert abs(mat.mean()-float(r['delta']))<1e-12 and int(r['passed'])==int(mat.mean()>0 and (mat.sum(1)>0).sum()>=10 and (mat.sum(0)>0).sum()>=4)
    print(paired,'pairs',counts,'actions including controls',len(prof),'profile rows. GRU max error',err)
if __name__=='__main__':main()
