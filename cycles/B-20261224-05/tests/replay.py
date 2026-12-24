"""Reconstruct trained networks from observations, with a separate check of world receipts."""
from pathlib import Path
import io,sys,json,zipfile
import numpy as np
from learn import Net,ROLES,POINTS,STEPS,N,LOW,HIGH,unpack,pack,sample_world,train_batch

def arr(z,k):
    return np.load(io.BytesIO(z.read(k+'.npy')),allow_pickle=False)
def verify(nets,z,j):
    for role,net in zip(ROLES,nets):
        for k,v in net.p.items():
            ref=arr(z,f'{role}/{j}/{k}')
            assert v.shape==ref.shape and v.dtype==ref.dtype and v.tobytes()==ref.tobytes()
            assert np.isfinite(v).all()

def run(i):
    seed=5100000+i*101
    with zipfile.ZipFile(f'artifacts/search_{seed}.zip') as z:
        assert z.testzip() is None
        meta=json.loads(z.read('metadata.json'))
        assert meta['seed']==seed and meta['index']==i
        rng=np.random.default_rng(seed+11)
        logs=[arr(z,k) for k in ['receipt','active_log','independent_log']]
        assert all(a.shape==(STEPS,N) and a.dtype==np.uint32 for a in logs)
        nets=[Net(seed),Net(seed),Net(seed+1)]
        verify(nets,z,0)
        for j,(w,active,independent) in enumerate(zip(*logs)):
            assert np.array_equal(sample_world(rng)[0],w)
            prices=np.array([np.where(w//(2**b)%2,HIGH,LOW) for b in range(13,21)])
            for k,log in enumerate([active,independent]):
                a,y,free,s,decision,win=unpack(log)
                assert np.array_equal(pack(a,y,free,s,decision,win),log)
                assert (a<=2).all() and (free==w//16%2).all()
                for b in range(8):
                    assert np.array_equal(y[b],(a[b]>0)*(a[b]==w//4%4)*(w//(2**(5+b))%2))
                assert np.array_equal(s,((free+y.sum(0))>0)*(w//(2**k)%2))
                assert np.array_equal(win,decision==w%2)
                train_batch(nets[k],prices,tape=log)
            train_batch(nets[2],prices,tape=active,observer=True)
            for net in nets:net.step()
            if j+1 in POINTS:verify(nets,z,j+1)
        print(seed,'all three roles exact, all checkpoints, episodes',len(w)*STEPS,flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
