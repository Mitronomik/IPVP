from persist import *

def replay(i):
    seed=6200000+101*i
    net=begin(seed)
    rng=np.random.default_rng(seed+33)
    with zipfile.ZipFile(f'artifacts/long_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['status'])==(i,seed,'complete')
        for k,v in replace_reading(net,seed).items():assert np.array_equal(v,read(z,k))
        history=read(z,'world')
        log=read(z,'log')
        assert history.shape==log.shape==(4200,N)
        def verify(j):
            for k,v in net.p.items():
                ref=read(z,f'switch/{j}/{k}')
                assert ref.tobytes()==v.tobytes() and np.isfinite(v).all()
        verify(600)
        for j,(w,v) in enumerate(zip(history,log),601):
            assert np.array_equal(w,worlds(rng)[0])
            a,val,ans,gross=unpack(v)
            assert np.all(gross==.75) and np.array_equal(pack(a,val,ans,gross),v)
            bits=(w[:,None]>>np.arange(3))%2
            assert np.array_equal(val,(2*bits[np.arange(N),a.astype(int)-1]-1)*(a>0))
            hidden=(w//8)%4
            x=np.stack([np.where(hidden==1,0,2*bits[:,0]-1),np.where(hidden==2,0,2*bits[:,1]-1),np.ones(N)],1)
            _,_,adv=batch(net,x,np.zeros(N,bool),np.full(N,.04),tape=v)
            assert np.all(adv[1]==0)
            net.step()
            if j in SHOTS:verify(j)
        print(i,seed,'full visible replay, noise control and checkpoint weights exact',flush=True)
if __name__=='__main__':replay(int(sys.argv[1]))
