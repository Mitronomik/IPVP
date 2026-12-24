"""Reconstruct every update with only visible values, cue, posted rate and recorded outcomes."""
from split import *
import zipfile,io,json

def arr(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)

def replay(i):
    seed=6200000+101*i
    with zipfile.ZipFile(f'artifacts/split_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['status'])==(i,seed,'complete')
        history=arr(z,'world')
        assert history.shape==(1800,N)
        rng=np.random.default_rng(seed+11)
        for w in history:assert np.array_equal(worlds(rng)[0],w)
        count=0
        assert np.array_equal(arr(z,'switch/log')[1200],arr(z,'neutral/log')[0])
        for role in ROLES+('neutral',):
            net=copy.deepcopy(fork) if role=='neutral' else make(seed)
            log=arr(z,role+'/log')
            def verify(j):
                for k,v in net.p.items():
                    ref=arr(z,f'{role}/{j}/{k}')
                    assert ref.shape==v.shape and ref.dtype==v.dtype and np.isfinite(v).all()
                    assert ref.tobytes()==v.tobytes(),(i,role,j,k)
            if role!="neutral":verify(0)
            assert log.shape==(600 if role=='neutral' else 1800 if role=='switch' else 1200,N)
            start=1200 if role=='neutral' else 0
            for j,(w,v) in enumerate(zip(history[start:],log),1+start):
                a,val,ans,gross=unpack(v)
                assert np.array_equal(pack(a,val,ans,gross),v)
                bit=(w[:,None]>>np.arange(3))%2
                assert np.array_equal(val,(2*bit[np.arange(N),a.astype(int)-1]-1)*(a>0))
                shown=(w//8)%4
                paid=(w>=32) if role in ('mixed','ledger') else np.full(N,role=='switch' and j<=1200)
                cue=np.ones(N) if role in ('switch','neutral') else np.where(paid,1,-1)
                rate=np.where((role in ('ledger','neutral'))&~paid,0.,.04)
                x=np.stack([np.where(shown==1,0,2*bit[:,0]-1),np.where(shown==2,0,2*bit[:,1]-1),cue],1)
                assert np.array_equal(gross,np.where(paid,(ans==bit[:,:2]).mean(1),.75))
                _,loss,advantages=batch(net,x,paid,rate,tape=v)
                assert np.isfinite(loss) and np.all(advantages[1][~paid]==0)
                if role in ('ledger','neutral'):assert np.all(advantages[0][~paid]==0)
                net.step()
                if j in POINTS+SHIFT:verify(j)
                if role=='switch' and j==1200:
                    fork=copy.deepcopy(net)
                    for name in ('m','s'):
                        for k,val in getattr(net,name).items():
                            assert np.array_equal(val,arr(z,'fork/'+name+'/'+k))
                count+=len(v)
        print(i,seed,count,'full visible replay, receipts and weights exact',flush=True)

if __name__=='__main__':replay(int(sys.argv[1]))
