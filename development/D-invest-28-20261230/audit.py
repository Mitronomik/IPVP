"""Alternate computation using prefix integer sums and explicit per-state logic."""
from exam import *
from math import comb
def alt_facts(d):
    # Rebuild in original order after assigning random external identifiers
    base=d['base'];u=d['u']
    rho=d['rho'][:,None,:,None,None]
    flips=np.cumsum(u[None]<(2-rho),axis=-1)%2
    sign=base[None,...,None]*(1-2*flips)
    used=(base>0)&((base>0).cumsum(-1)<=2)
    cum=(sign*(np.arange(8)<d['h'][...,None,None])).sum(-1)
    raw=(cum*used).cumsum(-1)
    assert np.array_equal(d['ledger8'][...,1:],8*raw-d['c8'][...,None]*K[1:])
    assert not d['ledger8'][...,0].any()
    for slot in (1,2):
        assigned=(base==1)&((base==1).cumsum(-1)==slot)
        assert np.array_equal(d['first'][...,1:,slot-1],(assigned*sign[...,0]).cumsum(-1))
    assert not d['first'][...,0,:].any()
    for rho2 in (0,1,2):
        for h,c in PAIRS:
            e=d['expectation'][(d['rho'][:,None]==rho2)&(d['h']==h)&(d['c8']==c)]
            if not len(e):continue
            val=[]
            for k in range(9):
                gain=sum(min(j,2)*comb(k,j)/2**k for j in range(k+1))
                val.append(gain*sum((rho2/2)**j for j in range(1,h+1))-k*int(c)/8)
            assert np.all(e==val)
def alt_score(path,x):
    w=unpack(path)
    h=np.tanh(np.einsum('ij,jk->ik',x,w[0])+w[1])
    v=np.tanh(np.einsum('ij,jk->ik',h,w[2])+w[3])
    return np.einsum('ij,jk->ik',v,w[4])+w[5]
def audit(b,memories):
    d=read(f'exam{b}')
    for k,v in cases(b).items():assert np.array_equal(d[k],v)
    alt_facts(d)
    ids=rng(b,21).random((32,24,8)).argsort(-1)
    # external ID per display rank, reindex into the ID table
    by_id=np.take_along_axis(d['base'],np.argsort(ids,axis=-1),axis=2)
    rolls=np.take_along_axis(d['u'],np.argsort(ids,axis=-1)[...,None],axis=2)
    alt=dict(d,base=np.take_along_axis(by_id,ids,axis=2),u=np.take_along_axis(rolls,ids[...,None],axis=2))
    for k,v in facts(alt).items():assert np.array_equal(d[k],v)
    assert np.all(d['k'][:,:6,:,:,0]==d['k'][:,:6,:1,:,0])
    assert np.array_equal(d['k'][:,:6,0,:,:12],d['k'][:,:6,3,:,:12])
    assert np.array_equal(d['k'][:,:6,2,:,:12],d['k'][:,:6,4,:,:12])
    assert not (d['k']<0).any() and not (d['k']>8).any()
    for i,s in enumerate(SEEDS):
        w=read(f'weights{s}')['path']
        for p in (0,1,2):
            x=d['mem'][i,p].reshape(-1,8)
            mat=np.column_stack([x,np.tile(d['h'].ravel(),5)/8,np.tile(d['c8'].ravel(),5)/8])
            manual=alt_score(w[0 if p==1 else -1],mat)
            assert np.array_equal(manual.argmax(1),d['k'][i,p].ravel())
            if not p:
                for j,(h,c) in enumerate(PAIRS):
                    mat[:,8:]=[h/8,c/8]
                    q=alt_score(w[-1],mat)
                    assert np.array_equal(q.argmax(1),d['probe_k'][i,...,j].ravel())
                    idx=np.array([memories[0][tuple(t)] for t in x])
                    np.testing.assert_allclose(q*4,memories[1][i,j,idx],rtol=0,atol=1e-12)
        assert (d['k'][i,3]==read(f'cal{s}')['reward8'].sum(0).argmax()).all()
        assert np.array_equal(d['k'][i,6],d['expectation'].argmax(-1))
    assert not d['mem'][:,2].any()
    hist=np.zeros((5,7,5,32,8),dtype='i1')
    for t in range(24):
        assert np.array_equal(d['mem'][...,t,:],hist)
        for pol in (4,5):
            n=(hist[:,pol]>0).sum(-1)
            # Compare exact costs and gains by integer cross multiplication. A true tie buys less.
            num=np.ones_like(n) if pol==4 else np.where((hist[:,pol]<0).any(-1),0,2**n)
            den=np.full_like(n,2) if pol==4 else (2**n+1)
            k1=np.arange(1,9)
            opt=np.sum(8*(num*d['h'][:,t])[...,None]*k1>den[...,None]*d['c8'][:,t,None]*2**k1,axis=-1)
            assert np.array_equal(opt,d['k'][:,pol,:,:,t])
        for j in range(9):
            use=d['k'][...,t]==j
            assert np.all(~use|(d['net8'][...,t]==d['ledger8'][:,:,t,j]))
            assert np.all(~use[...,None]|(d['paid'][...,t,:]==d['first'][:,:,t,j]))
        pair=d['paid'][...,t,:]
        for j in range(2):
            append=np.concatenate([hist[...,1:],pair[...,j,None]],axis=-1)
            hist=np.where(pair[...,j,None]!=0,append,hist)
        hist[:,2]=0
    return d['k'].size
if __name__=='__main__':
    check();m=read('memory');ids={tuple(x):j for j,x in enumerate(m['states'])}
    assert len(ids)==511
    count=sum(audit(b,(ids,m['pred'])) for b in BLOCKS)
    print('OK',count,'decisions, signs, receipts, ranks, memory, alternative computation, permutation and exact expected values')
