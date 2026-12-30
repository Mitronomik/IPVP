"""Read-only validation of exam traces and paired D30 controls."""
from exam import *
from audit_train import receipts
def model(z,x):
    for w,b in zip(unpack(z)[::2],unpack(z)[1::2]):
        x=np.einsum('ij,jk->ik',x,w)+b
        if w.shape[-1]!=6:x=np.tanh(x)
    return x
def verify_policy(tab):
    for i,seed in enumerate(SEEDS):
        with np.load(sibling(30)/'raw/weights.npz') as old:w=old['path'][1,i,-1]
        q=np.column_stack([np.tile(MEM,(5,1)),F[:,:,[0,4,8,12,16]].reshape(-1,5)/4])
        a=np.tanh(np.einsum('ij,jk->ik',q,w[:416].reshape(13,32))+w[416:448])
        b=np.tanh(np.einsum('ij,jk->ik',a,w[448:960].reshape(32,16))+w[960:976])
        pred=(b@w[976:1072].reshape(16,6)+w[1072:]).argmax(1).reshape(5,512)
        assert np.all(tab[[15+i,20+i]]==pred)
        for k,name in enumerate(['Full','Clock']):
            weights=read(name+str(seed))['path'][-1]
            for t in range(96):
                x=np.zeros((2560,18));x[:,0]=(t+1)/96
                if k==0:x[:,1:]=F.reshape(-1,17)/4
                assert np.array_equal(model(weights,x).argmax(1).reshape(5,512),tab[k*5+i,t])
    assert np.array_equal(tab[:5],tab[10:15])
    assert (tab[25]==0).all() and (tab[26:31]==np.arange(1,6)[:,None,None,None]).all()
    assert (tab[31]==np.where((F[:,:,4:]>0).any(-1),0,5)).all()
def verify(block,tab):
    d=read(str(block));c,p,z=generate(block)
    assert all(np.array_equal(d[k],item) for k,item in zip(('c','plus','coins'),(c,p,z)))
    mask=np.unpackbits(d['bits'],axis=-1).astype(bool)
    for k in (0,1):
        m=mask[k];W,S=receipts(c if k else c*0+100,p,z)
        total=(m*W).sum(-1)-3*((d['order'][k]>=0)&(d['special'][k]<0))
        assert np.array_equal(total,d['paid2'][k])
        n=len(c);g,j,r=np.indices((N,5,n),dtype='i2')
        state=np.ones_like(g);a=g*0;last=state*(-1)
        opened=g*0-1;act=g*0;due=act-1;fired=act-1
        first=act-1;dead=act-1
        for t in range(96):
            buy=m[...,t]
            native=F[j,state,a]>0
            quiet=t-1-last
            eligible=(a==4)&(quiet==4)&(state>1)&(state%2==0)&~native
            ix=np.nonzero(eligible&(dead<0))
            locked=~(F[j[ix],state[ix],4:]>0).any(-1)
            dead[ix]=np.where(locked,t,-1)
            can=eligible&(opened<0)&((first<0)|(g<10)|(g>=20))
            ix=np.nonzero(can)
            act[ix]=tab[g[ix],t,j[ix],state[ix]]
            first[eligible&(first<0)]=t
            timer=(g==32)&(quiet>=16)&~native&(opened<0)
            act[timer]=6
            spend=(opened<0)&(act>0)
            due[spend]=t+np.where(timer[spend],0,3*(act[spend]-1))
            opened[spend]=t
            extra=(t==due)&(last<opened)&~native
            fired[extra]=t
            assert np.array_equal(buy,native|extra)
            last[buy]=t
            a=np.minimum(a+1,16)
            for u in (0,1):
                obs=S[:,t,u][r]
                hit=buy&(obs!=0)
                v=(state[hit]<<1)+(obs[hit]>0)
                state[hit]=np.where(v>=512,256+(v&255),v)
                a[hit]=0
        for tag,item in zip(['first','dead','order','special','act'],[first,dead,opened,fired,act]):
            assert np.array_equal(item,d[tag][k]),tag
    assert not ((mask[0]!=mask[1])&(np.arange(1,97)<=c[:,None])).any()
    if block<1600:
        with np.load(sibling(30)/f'raw/{block}.npz') as old:
            assert np.array_equal(c,old['nc'])
            assert np.array_equal(mask[:,[15,16,17,18,19,25]],old['nlog'][...,0][:,[5,6,7,8,9,15]]>0)
            assert np.array_equal(d['paid2'][:,[15,16,17,18,19,25]],old['nlog'][...,1][:,[5,6,7,8,9,15]].sum(-1))
    return mask.size
if __name__=='__main__':
    check('LOCK.sha256');tab=read('policy')['actions']
    verify_policy(tab)
    counts=[]
    for b in [*BLOCKS,*range(1501,1513)]:
        counts.append(verify(b,tab));print(b,counts[-1],flush=True)
    print('OK',sum(counts),'steps, D30 Preview and None matched all historical paths')
