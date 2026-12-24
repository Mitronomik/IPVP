"""Reproduce the 32 networks, choices and predictions using the stored streams."""
from paired import *
def verify(i):
    seed=8200000+101*i
    with zipfile.ZipFile(f'artifacts/paired_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert (meta['index'],meta['seed'],meta['external_reward'],meta['status'])==(i,seed,0,'complete')
        raw=(unpack(get(z,'stream'),(STEPS,25,N)),unpack(get(z,'prefix'),(24,POOL)),get(z,'length'),
             unpack(get(z,'views'),(2,POOL,4)))
        for v,ref in zip(raw,record(seed)):assert np.array_equal(v,ref)
        env=testenv(seed)
        for k,v in env.items():assert np.array_equal(v,get(z,'env/'+k))
        for s,tag in enumerate(MEMBERS):
            weights={}
            m,r,digest=from_rec(seed,raw,s,weights)
            assert digest==meta['order_hash']
            for k,val in weights.items():
                assert np.isfinite(val).all() and val.tobytes()==get(z,k).tobytes(),(i,k)
            for c in CASES:
                for k,v in testcase(m,r,env,s,c).items():
                    assert np.array_equal(v,get(z,f'{tag}/{c}/{k}')),(i,tag,c,k)
    print(i,seed,'both networks, actions and predictions exact',flush=True)
if __name__=='__main__':verify(int(sys.argv[1]))
