"""Reproduce the two sets of learned weights using only passive observations in the archives."""
from world import *

def replay(i):
    seed=7100000+101*i
    with zipfile.ZipFile(f'artifacts/train_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['external_reward'],meta['status'])==(i,seed,0,'complete')
        net=Memory(seed);head=Attention(seed+1)
        def verify(obj,prefix):
            for k,v in obj.p.items():
                target=array(z,prefix+'/'+k)
                assert np.isfinite(target).all() and v.shape==target.shape
                assert v.tobytes()==target.tobytes(),(i,k,prefix)
        verify(net,'mem/0');verify(head,'head/0')
        streams=unpack(array(z,'stream'),(STEPS,13,N))
        assert np.array_equal(encode(streams),array(z,'stream'))
        rng=np.random.default_rng(seed+11)
        loss=array(z,'loss_m')
        for j,r in enumerate(streams,1):
            assert np.array_equal(r,passive(rng,N,13))
            assert net.loss(r)==loss[j-1]
            net.step()
            if j in [600,1200]:verify(net,'mem/'+str(j))
        rec=unpack(array(z,'candidate'),(12,POOL))
        lens=array(z,'length')
        rng=np.random.default_rng(seed+12)
        assert np.array_equal(rec,passive(rng,POOL,12,True))
        assert np.array_equal(lens,rng.integers(11,size=POOL,dtype='uint8'))
        # Padding after the effective prefix cannot carry a signal.
        h,x,y=pool(net,rec,lens)
        alt=rec.copy()
        for j in range(10):alt[j,lens<=j]^=7
        new=pool(net,alt,lens)
        for t,v in zip(new,(h,x,y)):assert np.array_equal(t,v)
        digest=hashlib.sha256()
        loss=array(z,'loss_a')
        for j,ix in enumerate(schedules(seed),1):
            digest.update(ix.astype('<u2').tobytes())
            assert head.loss(h[ix],x[ix],y[ix])==loss[j-1]
            head.step()
            if j in [500,1000]:verify(head,'head/'+str(j))
        assert meta['order_hash']==digest.hexdigest()
    with zipfile.ZipFile(f'artifacts/life_{seed}.zip') as z:
        assert z.testzip() is None
        assert not array(z,'external_reward').any()
        for p,env in [('env/',physical(seed)),('panel/',history_panel(seed))]:
            for k,v in env.items():assert np.array_equal(array(z,p+k),v)
        for method in METHODS:
            log=array(z,method+'/log')
            h=passive_copy(net,log,method=='short')
            assert np.array_equal(h,array(z,method+'/final'))
        assert np.array_equal(array(z,'last'),passive_copy(net,array(z,'active/log'),True))
    print(i,seed,'all learned weights, schedules, worlds, panels, zero reward and visible replay exact',flush=True)
if __name__=='__main__':replay(int(sys.argv[1]))
