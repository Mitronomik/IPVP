"""Vectorized replicate of isolated interventions using alternative GRU computation."""
from sim import *
def verify():
    bykey={(r['panel'],int(r['block']),int(r['seed']),r['source'],r['scope']):r for r in rows('loss')}
    saved=read('isolated')['changed']
    def route(x,h,w):
        def mul(x,w):return np.einsum('bi,ij->bj',x,w)
        g=mul(np.c_[x,h],w[:480].reshape(20,24))+w[480:504]
        z,r=np.split(.5+.5*np.tanh(g/2),2,axis=1)
        tmp=mul(np.c_[x,h*r],w[504:744].reshape(20,12))+w[744:756]
        h=(1-z)*h+z*np.tanh(tmp)
        return h,(mul(h,w[756:816].reshape(12,5))+w[816:])[:,:4].argmax(1)
    count=0
    for b in BLOCKS:
        t=read('test%d'%b)
        for i,s in enumerate(SEEDS):
            w=read('fit%d'%s)['path'][-1]
            z=t['selected'][:,0,i,:,1:].transpose(1,0,2,3).reshape(T,-1).astype(int)
            a=z%4;n=z.shape[1];x=np.zeros((T,n,8))
            x[:,:,0]=2*np.tile(t['p'],8)-1
            x[1:,:,1:5]=np.eye(4)[a[:-1]]
            x[1:,:,5]=x[:-1,:,0]
            x[1:,:,6]=2*(z[:-1]//4%2)-1
            x[1:,:,7]=(np.where(z[:-1]>=8,-40,np.where(x[1:,:,6]>0,40,25))-(a[:-1]!=3))/40
            h=np.zeros((n,12));replacement=[]
            for j in range(T):
                if j:
                    modified=x[j].copy();modified[:,7]=.975
                    replacement.append(route(modified,h,w)[1])
                h,d=route(x[j],h,w)
                assert np.array_equal(d,a[j])
            mask=(z[:-1]>=8)&(a[:-1]!=3)&(np.arange(63)[:,None]>=np.tile(t['tau'],8))
            cf=np.where(mask,np.stack(replacement),-1)
            assert np.array_equal(cf.reshape(63,4,2,64).transpose(1,0,2,3),saved[b-1901,:,i])
            count+=mask.sum()
            for j,p in enumerate(PANELS):
                k=slice(j*128,j*128+128)
                for source in ('old','spare'):
                    v=mask[:,k]&((a[:-1,k]==0)==(source=='old'))
                    for scope in ('all','first'):
                        m=v if scope=='all' else v&(np.arange(63)[:,None]==v.argmax(0))
                        r=bykey[p,b,s,source,scope]
                        assert int(r['n'])==m.sum()
                        assert int(r['actual_leave'])==np.count_nonzero(m&(a[1:,k]!=a[:-1,k]))
                        assert int(r['masked_leave'])==np.count_nonzero(m&(cf[:,k]!=a[:-1,k]))
    print(count,'one-step choices and group leave counts verified')
if __name__=='__main__':verify()
