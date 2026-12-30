"""Saved-output audit. Alternative sign, numeric, transition and event reconstruction."""
from exam import *
from audit_train import payments
def check_table(lut):
    X=lut['states']
    assert len({tuple(x) for x in X[1:]})==511
    assert np.array_equal(np.sum((X[1:]!=0),axis=-1),np.floor(np.log2(np.arange(1,512))))
    for i,s in enumerate(SEEDS):
        for p,a in enumerate(['Native','NoAge','StaticTrain','Native','Native']):
            w=unpack(read(a+str(s))['path'][0 if p==4 else -1])
            for age in range(17):
                x=np.column_stack([X,np.full(len(X),0 if p in (1,3) else age/16.)])
                for j in [0,2,4]:
                    x=np.einsum('ij,jk->ik',x,w[j])+w[j+1]
                    if j<4:x=np.tanh(x)
                out=x[:,0]*8
                np.testing.assert_allclose(out,lut['values'][i,p,:,age],atol=1e-12,rtol=0)
                assert np.array_equal(out>0,lut['values'][i,p,:,age]>0)
                window=lut['values'][i,p,:,age:]>0
                assert np.array_equal(np.where(window.any(1),window.argmax(1),-1),lut['wait'][i,p,:,age])
def check_all():
    check();lut=read('lookup');check_table(lut)
    assert np.all(lut['values'][:,3]==lut['values'][:,0,:,:1])
    cal=read('cal');g=int(cal['g'])
    assert g==int((cal['buy']*cal['y2']).sum((1,2)).argmax())
    detail={(int(r['block']),int(r['seed']),r['policy'],r['world']):r for r in rows('detail')}
    total=0;events=0
    for b in BLOCKS:
        d=read(f'exam{b}');results=read(f'delay{b}')
        for key,val in situations(b).items():assert np.array_equal(d[key],val)
        k=d['buy'];idx=d['state'];age=d['age'];receipt=d['signal'];T=d['T']
        for j in range(6):
            rw,pair=payments(d,d['envs'][j])
            assert np.array_equal(pair,receipt[j]) and np.array_equal(rw,d['y2'][j])
        assert np.array_equal(k*d['y2'],d['paid2'])
        assert k[:,6].all() and not k[:,7].any()
        assert np.array_equal(k[:,8].sum(-1),k[:,0].sum(-1))
        assert np.array_equal(k[:,9].sum(-1),k[:,0].sum(-1))
        # Verify the age and history update independently by shifting actual signs
        hist=np.zeros((*idx.shape[:-1],8),'i1');counter=np.zeros(hist.shape[:-1],int)
        wait=np.zeros((6,64),int)
        for t in range(96):
            assert np.array_equal(hist,lut['states'][idx[...,t]]) and (idx[...,t]>=1).all()
            assert np.array_equal(counter,age[...,t])
            for p in range(5):
                assert np.array_equal(k[:,p,:,:,t],lut['values'][np.arange(5)[:,None,None],p,idx[:,p,:,:,t],counter[:,p]]>0)
            assert np.all(k[:,5,:,:,t]==(wait==0))
            wait=np.where(wait==0,g*(receipt[:,:,t].min(-1)<0),wait-1)
            sig=receipt[:,:,t]*k[:,:5,:,:,t,None]
            for j in range(2):
                new=np.concatenate([hist[...,1:],sig[...,j,None]],axis=-1)
                hist=np.where(sig[...,j,None]!=0,new,hist)
            counter=np.where((sig!=0).any(-1),0,np.minimum(counter+1,16))
        for i,s in enumerate(SEEDS):
            for p,name in enumerate(METHODS):
                for j,env in enumerate(ENVS):
                    row=detail[b,s,name,env]
                    assert abs(float(row['net'])-d['paid2'][i,p,j].sum()/12288)<1e-12
                    assert abs(float(row['rate'])-k[i,p,j].mean())<1e-12
            for u,when in enumerate(T.astype(int)):
                for p in range(10):
                    quiet,rec=k[i,p,:2,u]
                    first=next((x for x in range(when,96) if rec[x]),96)
                    assert results['first'][i,p,u]==first-when
                    paused=not rec[when-3:when].any()
                    assert paused==results['pause'][i,p,u]
                    assert (paused and first<when+16)==results['quick'][i,p,u]
                    if p<8:
                        assert np.array_equal(quiet[:first+1],rec[:first+1])
                        inf=next((x for x in range(when,96) if rec[x] and receipt[1,u,x,0]!=0),96)
                        assert np.array_equal(quiet[:inf+1],rec[:inf+1])
                    if p<5:
                        count=0
                        a=np.flatnonzero(quiet)
                        for x,y in zip(a,a[1:]):
                            if y-x>=4 and -1 in receipt[0,u,x]:
                                j=idx[i,p,0,u,y]
                                assert age[i,p,0,u,x+1]==0 and lut['wait'][i,p,j,0]==y-x-1
                                count+=1
                        assert (count>0)==results['strict'][i,p,u]
                        events+=count
                for j in range(6):
                    n=int(k[i,0,j,u].sum())
                    even=[int((z+.5)*96/n) for z in range(n)]
                    assert np.array_equal(np.flatnonzero(k[i,8,j,u]),even)
                    assert np.array_equal(np.flatnonzero(k[i,9,j,u]),sorted(d['order'][u,:n]))
        total+=k.size
    assert events==len(rows('events'))
    print('OK',total,'actions',events,'strict events',len(detail),'profile rows. All paired histories, numeric decisions and budgets matched.')
if __name__=='__main__':check_all()
