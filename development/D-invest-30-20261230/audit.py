"""Audit saved outcomes, the opportunity boundary and decisions from all model weights."""
from check_train import verify
from core import *
def decisions(h,v,W):
    out=[]
    for arm,cols in zip(ARMS,([0,1,2,3,4],[0,4,8,12,16],[0])):
        x=np.zeros((len(h),13));x[:,:8]=MEM[h];x[:,8:8+len(cols)]=v[:,cols]*.25
        this=[]
        for w in W[len(out)]:
            cur=x
            for i,j,z,y in [(0,416,13,32),(448,960,32,16),(976,1072,16,6)]:
                cur=np.einsum('ij,jk->ik',cur,w[i:j].reshape(z,y))+w[j:j+y]
                if y!=6:cur=np.tanh(cur)
            this.append(cur*128)
        out.append(this)
    return np.array(out)
def naturalcheck(u,block,table,paths):
    c,p,_,b=world(rng(block,13),64,96)
    assert np.array_equal(u['nc'],c)
    who,s,r=np.indices((16,5,64)).reshape(3,-1)
    n=len(r)
    for k in (0,1):
        l=u['nlog'][k].reshape(n,96,4);now=u['nwhen'][k].ravel()
        a=u['naction'][k].ravel()
        assert np.array_equal(now.reshape(16,-1),np.tile(now[-320:],(16,1)))
        seen=np.zeros(n,bool);age=np.zeros(n,int);mem=np.zeros((n,8),int)
        j=np.ones(n,int);pending=np.full(n,200)
        lock=np.full(n,-1);reach=np.full(n,-1)
        for t in range(96):
            assert np.array_equal(mem,MEM[j])
            base=F[s,j,age]>0
            first=~seen&(mem[:,-1]<0)&(age==4)&~base
            if t>=4:first&=~l[:,t-4:t,0].any(1)
            assert np.array_equal(first,now==t)
            assert np.array_equal(j[first],u['nkey'][k].ravel()[first])
            assert np.array_equal(a[first],table[who[first],s[first],j[first]])
            seen|=first
            dead=(F[s,j].max(1)<=0)
            lock[(lock<0)&dead]=t
            reach[(reach<0)&dead&(age==4)&(mem[:,-1]<0)]=t
            reserve=first&(a!=0)
            pending[reserve]=t+3*(a[reserve]-1)
            assert np.array_equal(l[:,t,0],np.where(base,1,np.where(pending==t,2,0)))
            buy=l[:,t,0]>0
            pending[buy]=200
            total=np.zeros(n,int)
            for i in [0,1]:
                placed=buy&(p[r,t].sum(1)>i)
                signs=np.where((k&(c[r]<=1+t))[:,None]>0,1,b[r,t,i]*2-1)
                total+=placed*signs.sum(1)
                x=l[:,t,2+i]
                assert np.array_equal(x,placed*signs[:,0])
                mem[placed]=np.c_[mem[placed,1:],x[placed]]
                nxt=2*j[placed]+(x[placed]>0)
                j[placed]=np.where(nxt>=512,(nxt&255)+256,nxt)
            age=np.where(l[:,t,2]!=0,0,np.minimum(age+1,16))
            assert np.array_equal(l[:,t,1],2*total-3*base.astype(int)-3*reserve)
        assert not a[~seen].any()
        if k:
            miss=~((l[:,:,0]!=0)&(np.arange(1,97)>=c[r,None])).any(1)
            for ix in np.flatnonzero(miss&(who==15)):
                paths.append(dict(block=block,seed=SEEDS[s[ix]],stream=r[ix],change=c[r[ix]],offer=now[ix]+1,lock=lock[ix]+1,
                          eligible_lock=reach[ix]+1,history=j[ix],final_age=age[ix]))
def main():
    check('LOCK.sha256')
    W=read('weights')['path'][:,:,-1]
    lut=decisions(np.tile(np.arange(512),5),F.reshape(-1,17),W).argmax(-1).reshape(15,5,512)
    table=np.concatenate((lut,lut[:1]*0))
    paths=[];stats=[];nlog=0
    for block in BLOCKS:
        u=read(str(block))
        for z in ['x','z']:
            s,h,v=[u[z+k] for k in ('s','h','v')]
            if z=='x':
                ss,hh,_,vv=contexts(rng(block,10),256)
                assert np.array_equal(ss,s) and np.array_equal(hh,h) and np.array_equal(vv,v) and not np.isin(h,IDS).any()
            else:
                assert not s.any() and np.array_equal(h,np.tile(IDS.repeat(64),3))
                vv=F[s,h];vv[256:512,5]=.25;vv[512:,16]=.25
                assert np.array_equal(vv,v)
            est=decisions(h,v,W)
            np.testing.assert_allclose(est,u[z+'scores'],rtol=0,atol=1e-10)
            assert np.array_equal(est.argmax(-1),u[z+'scores'].argmax(-1))
            if z=='z':assert np.array_equal(est[:,:,:256],est[:,:,256:512])
            c,p,_,b=world(rng(block,11 if z=='x' else 12),256)
            if z=='z':c,p,b=[np.concatenate([x]*3) for x in (c,p,b)]
            assert np.array_equal(c,u[z+'c'])
            for k in (0,1):
                for a in range(6):
                    log=u[z+'log'][k,a]
                    verify(s,h,v,np.full(len(h),a),log,c if k else np.full(len(h),100),p,b)
                    nlog+=log.shape[0]*40
            if z=='x':
                perm=v.max(-1)<=0
                assert np.array_equal(perm,~u['xlog'][1,0,:,:,0].any(1))
                for i,arm in enumerate(ARMS):
                    for j,seed in enumerate(SEEDS):
                        act=est[i,j].argmax(1)
                        seq=u['xlog'][1,act,np.arange(len(h))]
                        empty=(seq[:,:,0]==2)&(seq[:,:,2]==0)
                        success=(seq[:,-12:,0]==1).sum(1)>=8
                        success&=(((seq[:,:,2:]==1).any(2))&(np.arange(4,44)>=c[:,None])).any(1)
                        stats.append(dict(block=block,policy=arm,seed=seed,traps=perm.sum(),orders=(act[perm]>0).sum(),
                            no_first_sign=empty[perm].sum(),success_after_empty=(success&perm&empty.any(1)).sum(),
                            success=success[perm].sum(),aliases=((v[:,[0,4,8,12,16]].max(1)<=0)!=perm).sum()))
        naturalcheck(u,block,table,paths)
        nlog+=u['nlog'].size//4
    write('miss_paths',paths);write('empty_probe',stats)
    print(nlog,'steps checked. All selected outcomes, internal inputs, policies and suppression intervals verified.')
    print('Original natural misses',len(paths),'enter actual lock',sum(x['lock']>0 for x in paths),'offer before lock',sum(0<x['offer']<x['lock'] for x in paths))
    for arm in ARMS:
        print(arm,{k:int(sum(r[k] for r in stats if r['policy']==arm)) for k in list(stats[0])[3:]})
if __name__=='__main__':main()
