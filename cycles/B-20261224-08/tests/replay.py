"""Reproduce the two networks from visible records, then reproduce all test worlds."""
from world import *

def replay(i):
    seed=8100000+i*101
    net=State(seed);router=Router(seed+1)
    with zipfile.ZipFile(f'artifacts/train_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['status'],meta['external_reward'])==(i,seed,'complete',0)
        def verify(obj,prefix):
            for k,v in obj.p.items():
                target=get(z,prefix+'/'+k)
                assert np.isfinite(target).all() and v.shape==target.shape
                assert v.tobytes()==target.tobytes(),(i,k,prefix)
        verify(net,'memory/0');verify(router,'router/0')
        streams=unpack(get(z,'stream'),(STEPS,25,N))
        assert np.array_equal(pack(streams),get(z,'stream'))
        rng=np.random.default_rng(seed+11)
        loss=get(z,'loss_m')
        for j,r in enumerate(streams,1):
            original,laws=history(rng,N)
            assert np.array_equal(r,original) and not np.isin(laws,UNSEEN).any()
            assert net.loss(r)==loss[j-1]
            net.step()
            if j in [800,1600]:verify(net,'memory/'+str(j))
        rec=unpack(get(z,'prefix'),(24,POOL));ll=get(z,'length')
        views=unpack(get(z,'views'),(2,POOL,4))
        for a,b in zip(separate(np.random.default_rng(seed+12)),(rec,ll,views)):
            assert np.array_equal(a,b)
        x,y=pairs(net,rec,ll,views)
        altered=rec.copy()
        for j in range(24):altered[j,ll<=j]^=15
        xx,yy=pairs(net,altered,ll,views)
        assert np.array_equal(xx,x) and np.array_equal(yy,y)
        digest=hashlib.sha256();loss=get(z,'loss_q')
        for j,ix in enumerate(schedule(seed),1):
            digest.update(ix.astype('<u4').tobytes())
            assert router.loss(x[ix],y[ix])==loss[j-1]
            router.step()
            if j in [500,1000]:verify(router,'router/'+str(j))
        assert digest.hexdigest()==meta['order_hash']
    with zipfile.ZipFile(f'artifacts/test_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['status'])==(i,seed,'complete')
        assert not get(z,'external_reward').any()
        e=worlds(seed)
        for k,v in e.items():assert np.array_equal(v,get(z,'world/'+k))
        out=simulate(net,router,e)
        for arm,result in out.items():
            for k,v in result.items():
                stored=get(z,arm+'/'+k)
                if stored.shape!=v.shape:
                    assert arm in ARMS[4:] and k in ('states','pred')
                    v=v[[0,-1]]
                assert np.array_equal(stored,v),(seed,arm,k)
            actual=replay_from_inputs(net,e['past'],get(z,arm+'/observed'))
            assert np.array_equal(actual,get(z,arm+'/states')[-1])
        print(i,seed,'exact weights, action logs, all 8 branches, predictions and states',flush=True)

def replay_from_inputs(net,past,new):
    h=np.zeros((W,D),net.dtype)
    for r in past:h=net.update(h,r)
    for r in new:
        used=r!=255
        h[used]=net.update(h[used],r[used])
    return h
if __name__=='__main__':replay(int(sys.argv[1]))
